"""Check the deployed graph against original unified.predict on the same SMILES."""
import argparse
import csv
import json
from pathlib import Path
import sys
import numpy as np
import torch
from rdkit import Chem, RDLogger

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from backend.unified_runtime import SCHEMA, infer


def check(research, checkpoint):
    sys.path.insert(0, str(research))
    from unified.predict import predict, restore
    torch.set_num_threads(1)
    RDLogger.DisableLog("rdApp.warning")
    assets = restore(checkpoint)
    with (research / "outputs/unified/example_predictions.csv").open(encoding="utf-8-sig") as f:
        examples = list(csv.DictReader(f))
    atlas = json.loads((ROOT / 'src/research-data.json').read_bytes())['records']
    smiles = [row['smiles'] for row in examples] + [row['smiles'] for row in atlas]
    smiles.extend(['CCO', 'CC(=O)Nc1ccc(O)cc1', 'CC(=O)Oc1ccccc1C(=O)O', 'C', '[Na+].[Cl-]',
                   'CC', 'O=Cc1ccc2c(c1)OCO2', 'COC(=O)[C@@H](Cc1ccccc1)NC(=O)[C@@H](N)CC(=O)O'])
    columns = SCHEMA['binary'] + SCHEMA['regression'] + [
        SCHEMA['category']+'_'+k for k in SCHEMA['classes']
    ] + ['gate_sequence', 'gate_graph', 'gate_geometry']
    ref = predict(smiles, assets)
    values = []
    for i, s in enumerate(smiles):
        ep, gates, status, _ = infer(s, Chem.MolFromSmiles(s))
        assert status == ref.geometry[i], (i, s, status, ref.geometry[i])
        assert ep['category']['label'] == ref[SCHEMA['category']][i]
        values.append([*ep['binary'].values(), *ep['regression'].values(),
                       *ep['category']['probabilities'].values(), *gates])
    values = np.asarray(values)
    expected = ref[columns].to_numpy()
    scale = np.ones(len(columns))
    scale[47:85] = assets[2]['stats']['sigma'].numpy()
    j = 47 + SCHEMA['log_index']
    def compare(x, y):
        diff = np.abs(x-y)/scale
        diff[:,j] = np.abs(np.log1p(x[:,j])-np.log1p(y[:,j])) / scale[j]
        print("Largest normalized deviations", sorted(zip(diff.max(0).tolist(), columns), reverse=True)[:6])
        print("ESOL absolute error, gates", np.max(np.abs(x[:,50] - y[:,50])), diff[:,-3:].max())
        print("Worst case", np.unravel_index(np.argmax(diff), diff.shape))
        return diff.max()
    print(len(smiles), "fresh predictions")
    error = compare(values, expected)
    print(len(examples), "published examples")
    assert error < 0.001
    expected_examples = np.array([[float(r[k]) for k in columns] for r in examples])
    compare(values[:len(examples)], expected_examples)
    # Same tolerance as unified/verify.py for re-embedded molecular coordinates.
    np.testing.assert_allclose(values[:len(examples)], expected_examples, atol=0.01, rtol=0.003)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('research', type=Path)
    parser.add_argument('checkpoint', type=Path)
    args = parser.parse_args()
    check(args.research, args.checkpoint)
