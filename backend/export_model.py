"""Export the bundled ESOL checkpoint and compare all heads with PyTorch."""
import hashlib
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch

from features import MolecularFeaturizer
from model_architecture import TriBioNodeV2Model

base = Path(__file__).parent
checkpoint = base / 'model.pt'
target = base / 'model.onnx'
torch.set_num_threads(1)
state = torch.load(checkpoint, map_location='cpu', weights_only=True)
print(state['config'], state['test_metrics'])
model = TriBioNodeV2Model(**state['config'])
model.load_state_dict(state['model_state_dict'], strict=True)
model.eval()
features = MolecularFeaturizer()
names = [k for k in features.featurize_smiles('CCO') if k != 'smiles']
outputs = ['pred_v1', 'pred_v2', 'pred_v3', 'preds', 'gate_weights']


class Export(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.model = model

    def forward(self, *args):
        result = self.model(dict(zip(names, args)))
        return tuple(result[k] for k in outputs)


def inputs(smiles):
    data = features.featurize_smiles(smiles)
    return tuple(torch.from_numpy(data[k])[None] for k in names)


net = Export().eval()
torch.backends.mha.set_fastpath_enabled(False)
torch.onnx.export(net, inputs('CCO'), str(target), input_names=names,
                  output_names=outputs, opset_version=17, dynamo=False)
graph = onnx.load(target)
onnx.helper.set_model_props(graph, {'checkpoint': hashlib.sha256(checkpoint.read_bytes()).hexdigest()})
onnx.checker.check_model(graph)
onnx.save(graph, target)
session = ort.InferenceSession(str(target))
torch.backends.mha.set_fastpath_enabled(True)
with torch.inference_mode():
    for smiles in ['CCO', 'CC(=O)Nc1ccc(O)cc1', 'CC(=O)Oc1ccccc1C(=O)O', 'Cn1c(=O)c2c(ncn2C)n(C)c1=O']:
        args = inputs(smiles)
        batch = dict(zip(names, args))
        result = session.run(outputs, {i.name: batch[i.name].numpy() for i in session.get_inputs()})
        for ref, actual in zip(net(*args), result):
            np.testing.assert_allclose(actual, ref.numpy(), atol=1e-5, rtol=1e-5)
        print(smiles, np.concatenate([v.flatten() for v in result]))

