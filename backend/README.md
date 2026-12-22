# TriBioNode ESOL inference

Run from backend with Python 3.11. Install with `pip install -r requirements.txt` and start with `uvicorn app:app`. Vercel routes /api to this service. For separate local development, proxy /api to port 8000.

POST /api/predict accepts JSON such as `{"smiles":"CCO"}`. GET /api/health reports the source checkpoint SHA-256. The API canonicalizes SMILES, computes RDKit features and runs the exported network on CPU. Outputs are predicted log10 mol/L and learned routing weights. The fused head uses both gated and cross-modal features. Errors never trigger synthetic predictions.

To rebuild model.onnx from model.pt, install CPU torch 2.6.0 and onnx in the same environment, then run `python export_model.py`. This checks all four predictions and gates against PyTorch on four molecules. Keep training dependencies out of the production environment.

The saved atlas is an earlier evaluation. Canonicalization and regenerated conformers can change predictions. Comparing the original 113 ESOL strings to the training repository CSVs yielded a maximum absolute fused difference of 0.063 log units (rounded up). These are research estimates.

## Frozen checkpoint gate audit

From the repository root with CPU PyTorch and NumPy installed, run `python scripts/audit_gates.py path/to/ADD_thesis/outputs`. The script checks SMILES, targets, stored features, routing weights and all four heads against the original CSV and NPZ exports before changing the gating calculation.

| Gate on the same 113 saved test embeddings | RMSE | MAE | R² |
| --- | ---: | ---: | ---: |
| Learned | 1.2279 | 0.9519 | 0.6246 |
| Equal thirds | 1.3457 | 1.0953 | 0.5492 |

View 3 received the largest weight on all 113 rows, averaging 98.50%. The closest individual head was View 1 on 30 rows, View 2 on 34 and View 3 on 49. Routing weights do not estimate head accuracy. This exploratory test replaces only the weights in the gated feature sum. It leaves cross-modal fusion and the prediction head fixed. It does not estimate how a separately trained equal-weight network would perform. Do not tune against this test set.
