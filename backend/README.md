# TriBioNode ESOL inference

Run from backend with Python 3.11. Install with `pip install -r requirements.txt` and start with `uvicorn app:app`. Vercel routes /api to this service. For separate local development, proxy /api to port 8000.

POST /api/predict accepts JSON such as `{"smiles":"CCO"}`. GET /api/health reports the source checkpoint SHA-256. The API canonicalizes SMILES, computes RDKit features and runs the exported network on CPU. Outputs are predicted log10 mol/L and learned routing weights. The fused head uses both gated and cross-modal features. Errors never trigger synthetic predictions.

To rebuild model.onnx from model.pt, install CPU torch 2.6.0 and onnx in the same environment, then run `python export_model.py`. This checks all four predictions and gates against PyTorch on four molecules. Keep training dependencies out of the production environment.

The saved atlas is an earlier evaluation. Canonicalization and regenerated conformers can change predictions. Comparing the original 113 ESOL strings to the training repository CSVs yielded a maximum absolute fused difference of 0.063 log units (rounded up). These are research estimates.
