import json
import logging
import os
from pathlib import Path
from typing import Any, Dict, List, Optional

from fastapi import FastAPI, HTTPException
from mangum import Mangum
from pydantic import BaseModel, Field
from rdkit import Chem
from rdkit.Chem import Descriptors, rdMolDescriptors
# The slim Linux runtime does not provide the X11 dependencies of RDKit's Cairo build.
drawing = Path(__file__).with_name("drawing_libs")
if drawing.is_dir():
    import ctypes
    import sys
    if sys.platform == "linux":
        for library in json.loads((drawing / "order.json").read_bytes()):
            ctypes.CDLL(str(drawing / library), mode=ctypes.RTLD_GLOBAL)

from rdkit.Chem.Draw import rdMolDraw2D

if __package__:
    from .unified_runtime import SCHEMA, infer
else:
    from unified_runtime import SCHEMA, infer

app = FastAPI(title="TriBioNode Unified inference")
logger = logging.getLogger(__name__)
checkpoint = SCHEMA['checkpoint']
source = 'TriBioNode Unified ONNX ' + checkpoint[:12]
esol = json.loads(Path(__file__).with_name("esol.json").read_bytes())
esol_url = f"https://github.com/deepchem/deepchem/blob/{esol['revision']}/datasets/delaney-processed.csv"


@app.get("/")
@app.get("/api")
@app.get("/health")
@app.get("/api/health")
def health():
    return {"status": "healthy", "modelLoaded": True, "engine": source,
            "checkpointSha256": checkpoint, "release": os.getenv("TRIBIONODE_RELEASE")}


class PredictRequest(BaseModel):
    smiles: str = Field(..., max_length=512, example="CC(=O)Oc1ccccc1C(=O)O", description="Valid SMILES sequence")


class Measurement(BaseModel):
    name: str
    logS: float
    line: int


class PredictResponse(BaseModel):
    success: bool
    smiles: str
    canonicalSmiles: str
    predictions: Dict[str, float]
    endpoints: Dict[str, Any]
    geometryStatus: str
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
    # The reference encoder and conformer depend on SMILES order. Use the
    # canonical string only for looking up experimental records.
    svg = generate_structure_svg(Chem.Mol(mol))
    try:
        endpoints, gates, status, xyz = infer(smiles_clean, mol)
    except (RuntimeError, ValueError) as exc:
        logger.exception("Unified inference failed")
        raise HTTPException(503, "Unified inference failed. No prediction was generated.") from exc
    conformer = None
    if len(xyz):
        conformer = {
            "atoms": [{"element": a.GetSymbol(), "position": xyz[a.GetIdx()].tolist()}
                      for a in mol.GetAtoms()],
            "bonds": [{"start": b.GetBeginAtomIdx(), "end": b.GetEndAtomIdx(),
                       "order": int(b.GetBondTypeAsDouble())} for b in mol.GetBonds()],
            "method": "RDKit ETKDGv3 / MMFF94",
        }
    heavy_atoms = mol.GetNumHeavyAtoms()
    ring_count = rdMolDescriptors.CalcNumRings(mol)
    mol_weight = round(Descriptors.MolWt(mol), 2)
    logp = Descriptors.MolLogP(mol)
    tpsa = Descriptors.TPSA(mol)
    return PredictResponse(
        success=True,
        smiles=smiles_clean,
        canonicalSmiles=canonical_smiles,
        predictions={"fused": endpoints["regression"]["ESOL_measured_logS"]},
        endpoints=endpoints,
        geometryStatus=status,
        gates=gates,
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
