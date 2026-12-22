import json
import unittest
from collections import Counter

from rdkit import Chem
from prepare_esol import ROOT, prepare


class EsOLTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.index = json.loads((ROOT / "backend/esol.json").read_bytes())["records"]

    def test_coverage_and_splits(self):
        rows = [row for entries in self.index.values() for row in entries]
        self.assertEqual(len(rows), 1128)
        self.assertEqual(len(self.index), 1117)
        self.assertEqual(sorted(row['line'] for row in rows), list(range(2, 1130)))
        self.assertEqual(Counter(r["split"] for r in rows), dict(training=902, validation=113, test=113))
        for entries in self.index.values():
            self.assertEqual(len({r["split"] for r in entries}), 1)

    def test_measured_column_and_exact_structure(self):
        key = Chem.MolToSmiles(Chem.MolFromSmiles('Oc1ccc(NC(C)=O)cc1'))
        self.assertEqual(self.index[key], [
            {"name": "p-Hydroxyacetanilide", "line": 917, "logS": -1.03, "split": "training"}
        ])
        self.assertNotIn("CC(=O)Oc1ccccc1C(=O)O", self.index)
        self.assertEqual([r["logS"] for r in self.index["OCC(O)C(O)C(O)C(O)CO"]], [0.06, 1.09])

    def test_unverified_file_rejected(self):
        with self.assertRaisesRegex(ValueError, "Unexpected ESOL"):
            prepare(b"smiles,logS\nCC,0\n")
