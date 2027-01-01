"""Export the pinned research model as two CPU graphs for one SMILES per request."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import onnx
import torch
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "backend"
CHECKPOINT = "ab1bb9364013c539e0f94024dc8d01cb7df32b7a99b10ded459188cbce66510f"


class Language(nn.Module):
    def __init__(self, encoder):
        super().__init__()
        self.encoder = encoder

    def forward(self, ids):
        # One unpadded chunk, including the special tokens.
        return self.encoder(input_ids=ids, attention_mask=torch.ones_like(ids)).last_hidden_state[0]


class SingleMolecule(nn.Module):
    """Use the original layers with dynamic molecule sizes and no batch padding."""
    def __init__(self, model, stats):
        super().__init__()
        self.net = model
        self.register_buffer('mu', stats['mu'])
        self.register_buffer('sigma', stats['sigma'])
        self.p, self.q = stats['p'], stats['q']

    def graph(self, x, adjacency, groups, attrs):
        g = self.net.graph
        h = F.silu(g.atom(x))
        for layer in g.messages:
            h = h + F.silu(layer(torch.cat([h, adjacency @ h], 1)))
        motifs = g.motif(torch.cat([groups @ h, attrs], 1))
        # nn.MultiheadAttention tracing fixes the number of motifs at export.
        # Express the same self-attention with a runtime sequence dimension.
        t = g.transformer
        a = t.self_attn
        qkv = F.linear(motifs, a.in_proj_weight, a.in_proj_bias)
        depth = a.embed_dim // a.num_heads
        q, k, v = qkv.reshape(-1, 3, a.num_heads, depth).permute(1, 2, 0, 3).unbind(0)
        prob = ((q @ k.transpose(-1, -2)) / depth**0.5).softmax(-1)
        values = (prob @ v).transpose(0, 1).reshape(-1, a.embed_dim)
        h1 = t.norm1(motifs + a.out_proj(values))
        transformed = t.norm2(h1 + t.linear2(t.activation(t.linear1(h1))))
        return g.read(torch.cat([h.mean(0), transformed.mean(0)])[None])

    def spatial(self, x, xyz, neighbors):
        s = self.net.spatial
        h = F.silu(s.atom(x))
        neighbor = h[neighbors]
        delta = xyz[:, None] - xyz[neighbors]
        def radial(dist):
            return s.radial(dist.reshape(-1, 3)).reshape(neighbors.shape[0], neighbors.shape[1], 16)
        weights = s.coordinate(torch.cat([h[:, None].expand_as(neighbor), neighbor, radial(delta)], -1))
        refined = xyz + 0.25 * (delta * weights).mean(1)
        distances = radial(refined[:, None] - refined[neighbors])
        messages = s.message(torch.cat([neighbor, distances], -1))
        node = s.node(torch.cat([h, messages.mean(1)], 1))
        return s.read(node.mean(0, keepdim=True))

    def forward(self, language, atoms, adjacency, groups, attrs, xyz, neighbors, mask):
        m = self.net
        views = [m.language(language), self.graph(atoms, adjacency, groups, attrs),
                 self.spatial(atoms, xyz, neighbors)]
        z = torch.stack([norm(v) for norm, v in zip(m.norm, views)], 1)
        h, gates = m.fusion(z * mask[:, :, None], mask)
        out = m.output(h + m.residual(h))
        reg = out[:, self.p:self.q] * self.sigma + self.mu
        # Inverse log1p for QM9_A is applied in NumPy, which supports expm1.
        return out[:, :self.p].sigmoid(), reg, out[:, self.q:].softmax(1), gates


def save(module, inputs, outputs, axes, filename):
    path = OUT / filename
    torch.onnx.export(module.eval(), tuple(inputs.values()), str(path),
                      input_names=list(inputs), output_names=outputs,
                      dynamic_axes=axes, opset_version=17, dynamo=False)
    graph = onnx.load(path)
    onnx.helper.set_model_props(graph, {'checkpoint': CHECKPOINT})
    onnx.checker.check_model(graph)
    onnx.save(graph, path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('research', type=Path)
    parser.add_argument('checkpoint', type=Path)
    args = parser.parse_args()
    if hashlib.sha256(args.checkpoint.read_bytes()).hexdigest() != CHECKPOINT:
        raise ValueError("Unexpected unified checkpoint digest")
    sys.path.insert(0, str(args.research))
    from unified.predict import restore
    torch.set_num_threads(1)
    torch.backends.mha.set_fastpath_enabled(False)
    net, (encoder, vocab), state = restore(args.checkpoint)
    schema = state['schema']
    meta = {k: schema[k] for k in ('binary', 'regression', 'category', 'classes', 'aliases')}
    meta.update(vocab=vocab, checkpoint=CHECKPOINT, log_index=state['stats']['log_index'])
    save(Language(encoder), {'ids': torch.tensor([[12,16,16,19,13]])}, ['tokens'],
         {'ids': {1:'length'}, 'tokens': {0:'length'}}, 'unified_language.onnx')
    inputs = dict(language=torch.zeros(1,384), atoms=torch.zeros(8,79), adjacency=torch.eye(8),
                  groups=torch.zeros(3,8), attrs=torch.zeros(3,32), xyz=torch.zeros(8,3),
                  neighbors=torch.zeros(8,5,dtype=torch.int64), mask=torch.ones((1,3),dtype=torch.bool))
    axes = {'atoms': {0:'atoms_n'}, 'adjacency': {0:'atoms_n',1:'atoms_n'},
            'groups': {0:'motifs',1:'atoms_n'}, 'attrs':{0:'motifs'},
            'xyz':{0:'atoms_n'}, 'neighbors':{0:'atoms_n',1:'neighbors_n'}}
    save(SingleMolecule(net, state['stats']), inputs, ['binary','regression','category','gates'],
         axes, 'unified_model.onnx')
    (OUT/'unified_schema.json').write_text(json.dumps(meta, separators=(',',':')),encoding='utf8')


if __name__ == '__main__':
    main()
