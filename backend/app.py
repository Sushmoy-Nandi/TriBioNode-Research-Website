import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import onnxruntime as ort
from fastapi import FastAPI, HTTPException
from mangum import Mangum
from pydantic import BaseModel, Field
from rdkit import Chem
from rdkit.Chem import Descriptors, rdMolDescriptors
from rdkit.Chem.Draw import rdMolDraw2D

if __package__:
    from .features import MolecularFeaturizer
else:
    from features import MolecularFeaturizer

app = FastAPI(title="TriBioNode ESOL inference")
logger = logging.getLogger(__name__)
options = ort.SessionOptions()
options.intra_op_num_threads = 1
session = ort.InferenceSession(str(Path(__file__).with_name('model.onnx')), options,
                               providers=['CPUExecutionProvider'])
checkpoint = session.get_modelmeta().custom_metadata_map['checkpoint']
source = 'TriBioNode v2 ONNX ' + checkpoint[:12]
features = MolecularFeaturizer()
esol = json.loads(Path(__file__).with_name("esol.json").read_bytes())
esol_url = f"https://github.com/deepchem/deepchem/blob/{esol['revision']}/datasets/delaney-processed.csv"


@app.get("/")
@app.get("/api")
@app.get("/health")
@app.get("/api/health")
def health():
    return {"status": "healthy", "modelLoaded": True, "engine": source,
            "checkpointSha256": checkpoint}


class PredictRequest(BaseModel):
    smiles: str = Field(..., max_length=512, example="CC(=O)Oc1ccccc1C(=O)O", description="Valid SMILES sequence")


class Measurement(BaseModel):
    name: str
    logS: float
    split: str
    line: int


class PredictResponse(BaseModel):
    success: bool
    smiles: str
    canonicalSmiles: str
    predictions: Dict[str, float]
    gates: List[float]
    metrics: Dict[str, Any]
    structureSvg: Optional[str] = None
    conformer: Optional[Dict[str, Any]] = None
    modelSource: str
    measurements: List[Measurement]
    measurementSource: str


def generate_structure_svg(mol) -> Optional[str]:
    """Generates a clean inline 2D SVG representation of the molecule."""
    try:
        drawer = rdMolDraw2D.MolDraw2DSVG(320, 240)
        options = drawer.drawOptions()
        options.clearBackground = False
        options.bondLineWidth = 2
        options.additionalAtomLabelPadding = 0.15
        rdMolDraw2D.PrepareAndDrawMolecule(drawer, mol)
        drawer.FinishDrawing()
        return drawer.GetDrawingText()
    except Exception as e:
        logger.warning(f"Failed to generate SVG: {e}")
        return None



@app.post("/predict", response_model=PredictResponse)
@app.post("/api/predict", response_model=PredictResponse)
def predict(request: PredictRequest):
    smiles_clean = request.smiles.strip()
    if not smiles_clean or any(c.isspace() for c in smiles_clean):
        raise HTTPException(400, "Enter a single SMILES string without spaces.")
    mol = Chem.MolFromSmiles(smiles_clean)
    if mol is None or mol.GetNumAtoms() == 0:
        raise HTTPException(400, "Invalid SMILES string.")
    canonical_smiles = Chem.MolToSmiles(mol)
    if mol.GetNumAtoms() > features.max_atoms or len(canonical_smiles) > features.max_seq_len:
        raise HTTPException(422, "Model limit exceeded (64 atoms or 128 canonical characters).")
    mol = Chem.MolFromSmiles(canonical_smiles)
    data = features.featurize_smiles(canonical_smiles)
    if data is None:
        raise HTTPException(422, "Could not generate molecular geometry.")
    batch = {i.name: data[i.name][None] for i in session.get_inputs()}
    outputs = session.run(['pred_v1', 'pred_v2', 'pred_v3', 'preds', 'gate_weights'], batch)
    v1, v2, v3, fused = [x.item() for x in outputs[:4]]
    gates = outputs[4].flatten().tolist()
    if not np.isfinite([v1, v2, v3, fused, *gates]).all() or not np.isclose(sum(gates), 1):
        raise HTTPException(503, "Model returned invalid predictions.")
    conformer = {
        "atoms": [{"element": a.GetSymbol(), "position": data["pos_3d"][a.GetIdx()].tolist()}
                  for a in mol.GetAtoms()],
        "bonds": [{"start": b.GetBeginAtomIdx(), "end": b.GetEndAtomIdx(),
                   "order": int(b.GetBondTypeAsDouble())} for b in mol.GetBonds()],
        "method": "RDKit ETKDGv3"
    }
    heavy_atoms = mol.GetNumHeavyAtoms()
    ring_count = rdMolDescriptors.CalcNumRings(mol)
    mol_weight = round(Descriptors.MolWt(mol), 2)
    logp = Descriptors.MolLogP(mol)
    tpsa = Descriptors.TPSA(mol)
    svg = generate_structure_svg(mol)
    return PredictResponse(
        success=True,
        smiles=smiles_clean,
        canonicalSmiles=canonical_smiles,
        predictions={
            "view1": round(v1, 3),
            "view2": round(v2, 3),
            "view3": round(v3, 3),
            "fused": round(fused, 3)
        },
        gates=[round(g, 4) for g in gates],
        metrics={
            "atoms": heavy_atoms,
            "rings": ring_count,
            "mass": mol_weight,
            "logP": round(logp, 2),
            "tpsa": round(tpsa, 2)
        },
        structureSvg=svg,
        conformer=conformer,
        modelSource=source,
        measurements=esol["records"].get(canonical_smiles, []),
        measurementSource=esol_url,
    )


# AWS Lambda entrypoint
handler = Mangum(app) if Mangum is not None else None

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app:app", host="127.0.0.1", port=8000, reload=True)
