"""Build the ESOL measurement index without running the model or training."""
import argparse
import csv
import hashlib
import io
import json
import math
from pathlib import Path
from urllib.request import urlopen

from rdkit import Chem, rdBase
from rdkit.Chem.Scaffolds import MurckoScaffold

ROOT = Path(__file__).resolve().parents[1]
REVISION = "108af2176a5f876c2df1df922baadb02d647c826"
SOURCE = f"https://raw.githubusercontent.com/deepchem/deepchem/{REVISION}/datasets/delaney-processed.csv"
SHA256 = "8c06a76f0c6487d29ab0f903e6a7a7139f189ab3c1178f159c8be8964602f189"
TARGET = "measured log solubility in mols per litre"


def prepare(raw):
    if hashlib.sha256(raw).hexdigest() != SHA256:
        raise ValueError("Unexpected ESOL file. Check the pinned CSV revision and line endings.")
    groups = {}
    index = {}
    records = []
    for line, row in enumerate(csv.DictReader(io.StringIO(raw.decode("utf-8"))), 2):
        mol = Chem.MolFromSmiles(row["smiles"])
        measured = float(row[TARGET])
        if mol is None or not math.isfinite(measured):
            raise ValueError(f"Invalid ESOL measurement at line {line}")
        key = Chem.MolToSmiles(mol, isomericSmiles=True)
        record = {"line": line, "name": row["Compound ID"].strip(), "logS": measured}
        index.setdefault(key, []).append(record)
        scaffold = MurckoScaffold.MurckoScaffoldSmiles(mol=mol, includeChirality=False)
        groups.setdefault(scaffold, []).append((row["smiles"], record))
        records.append(record)

    # Reproduce train_and_save_model.py's stable largest-scaffold-first split.
    sizes = dict(training=0, validation=0, test=0)
    test = []
    for group in sorted(groups.values(), key=len, reverse=True):
        if sizes["training"] + len(group) <= 0.8 * len(records):
            split = "training"
        elif sizes["training"] + sizes["validation"] + len(group) <= 0.9 * len(records):
            split = "validation"
        else:
            split = "test"
            test.extend(group)
        sizes[split] += len(group)
        for _, record in group:
            record["split"] = split
    atlas = json.loads((ROOT / "src/research-data.json").read_bytes())["records"]
    if len(index) != 1117 or sizes != {"training": 902, "validation": 113, "test": 113}:
        raise ValueError("Unexpected ESOL structure count or split sizes")
    if len(test) != len(atlas) or any(
        smi.strip() != item["smiles"] or abs(record["logS"] - item["target"]) > 1e-5
        for (smi, record), item in zip(test, atlas)
    ):
        raise ValueError("Scaffold split disagrees with the saved ESOL SMILES or measurements")
    return {"revision": REVISION, "sha256": SHA256, "rdkit": rdBase.rdkitVersion, "records": index}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", type=Path, help="Local copy of the pinned CSV")
    args = parser.parse_args()
    raw = args.csv.read_bytes() if args.csv else urlopen(SOURCE, timeout=30).read()
    data = prepare(raw)
    output = ROOT / "backend/esol.json"
    output.write_bytes((json.dumps(data, separators=(",", ":")) + "\n").encode())
    print(f"Wrote {len(data['records'])} canonical structures to {output}")
