# TriBioNode Unified inference

From the website root, use Python 3.11 and install `backend/requirements.txt`. Run `python -m uvicorn backend.app:app --port 8000` after preparing the assets below. Vite forwards `/api` to this port in development.

`POST /api/predict` accepts one molecule, for example `{"smiles":"CCO"}`. Use the input order for inference and the canonical isomeric SMILES for experimental lookup. The API returns 47 binary probabilities, 38 regression values and three probabilities for one categorical target. The ESOL value is exposed as `predictions.fused` and `endpoints.regression.ESOL_measured_logS`. The three gates control feature routing. This checkpoint has no separate per-view ESOL heads. When conformer generation fails, the model masks the geometry view and reports its status.

`GET /api/health` returns the checkpoint digest. Both ONNX files must match the schema's checkpoint identifier. The original checkpoint SHA-256 is `ab1bb9364013c539e0f94024dc8d01cb7df32b7a99b10ded459188cbce66510f`.

## Prepare a release

Use [ADD_thesis at 3ccc104](https://github.com/fksifat/ADD_thesis/tree/3ccc104716ebb3ea1410ecd59b6b5929a0af78b1), including `unified/` and `outputs/unified/example_predictions.csv`. Keep the original checkpoint outside the website. Use a separate Python environment for export and parity checks. From the website root run these commands with your local paths.

```powershell
python -m pip install -r backend/requirements.txt
python -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install transformers==4.57.6 pandas onnx==1.24.0
$research = 'C:\path\to\ADD_thesis'
$checkpoint = 'C:\path\to\TriBioNode_unified.pt'
python scripts/export_unified.py $research $checkpoint
python scripts/check_unified.py $research $checkpoint
python scripts/prepare_drawing.py
```

The exporter checks the digest and writes `backend/unified_language.onnx`, `backend/unified_model.onnx` and `backend/unified_schema.json`. The parity check runs 129 inputs against PyTorch, including the eight published examples and cases without usable geometry. It also compares the examples to the research CSV. This checks numerical equivalence. It cannot establish accuracy on unseen molecules.

The last command rebuilds the committed Linux x86-64 drawing libraries and notices from checksum-pinned Debian packages. Skip it for local Windows development.

## Production deployment

Git contains the schema, drawing libraries and two encrypted ONNX files. Vercel production supplies `TRIBIONODE_MODEL_KEY` as a sensitive server variable. The API authenticates and decrypts both graphs in memory and checks their checkpoint IDs. Neither the raw checkpoint nor the plaintext Unified exports belong in Git. A production build from this commit needs no manual export.

To run locally without the production key, export the original checkpoint as above. A preview without the key cannot serve live inference. Never expose the key through a Vite variable or a preview of untrusted code.

For a future release, validate the replacement with the reference code, update its pinned digest, and use `python scripts/seal_unified.py` with a new 32-byte random secret supplied as hexadecimal via `TRIBIONODE_MODEL_KEY`. Keep the key in a secret manager and set the matching sensitive production variable when releasing the new files. Test the protected production build before switching traffic. Verify `/api/health` and `/api/predict` after promotion.

## Historical ESOL gate audit

The following experiment concerns the earlier model in the saved atlas.

From the repository root with CPU PyTorch and NumPy installed, run `python scripts/audit_gates.py path/to/ADD_thesis/outputs`. The script checks SMILES, targets, stored features, routing weights and all four heads against the original CSV and NPZ exports before changing the gating calculation.

| Gate on the same 113 saved test embeddings | RMSE | MAE | R² |
| --- | ---: | ---: | ---: |
| Learned | 1.2279 | 0.9519 | 0.6246 |
| Equal thirds | 1.3457 | 1.0953 | 0.5492 |

View 3 received the largest weight on all 113 rows, averaging 98.50%. The closest individual head was View 1 on 30 rows, View 2 on 34 and View 3 on 49. Routing weights do not estimate head accuracy. This exploratory test replaces only the weights in the gated feature sum. It leaves cross-modal fusion and the prediction head fixed. It does not estimate how a separately trained equal-weight network would perform. Do not tune against this test set.
