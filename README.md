# TriBioNode Research Website

The live FastAPI service runs TriBioNode Unified across 86 targets from 16 datasets. The React and Vite site shows ESOL solubility, three routing weights and all 88 numeric outputs. The saved atlas and its metrics describe an earlier model. It contains a searchable atlas of 113 saved ESOL test observations, genuine RDKit molecular structures, an interactive 3D conformer viewer, measured result charts, an implementation-aware architecture diagram, and source downloads.

## Run locally

Use Node.js 20.19+ (20.x), 22.12+ (22.x), or a later supported version. This project was verified with Node 24.19.0 and npm 10.8.0.

```powershell
npm ci
npm run dev
```

Open http://127.0.0.1:5173. The atlas is static. For live inference, [prepare the Unified assets](backend/README.md#prepare-a-release) once, then start the API in a second terminal with Python 3.11 in a virtual environment. Vite proxies /api to port 8000 in development.

```powershell
python -m pip install -r backend/requirements.txt
python -m uvicorn backend.app:app --host 127.0.0.1 --port 8000
```

## Verify and build

```powershell
npm run typecheck
npm run test:data
npm run build
npm run test:e2e
npm run preview
```

`test:data` uses Python's standard-library unittest runner. It checks generated metrics, molecule assets, geometry references, finite number validation, and rejected source alignment/gating/summary errors. The original-source checks are skipped if the original repository is unavailable; generated-artifact checks still run.

`test:e2e` uses installed Google Chrome through Playwright and starts the production preview automatically at port 4173 if it is not running. Install Chrome first, or change `channel: 'chrome'` in `playwright.config.ts` and install Playwright Chromium with `npx playwright install chromium`. Tests cover responsive layouts, search, examples, empty states, reset, clipboard success/failure, JSON downloads, 3D controls, view filters, source links, mobile navigation, and automated WCAG checks through axe. Screenshots and accessibility results are written to `artifacts/`. No pre-existing lint configuration was present; strict TypeScript checks run as part of the production build.

`npm run preview` serves `dist/` at http://127.0.0.1:4173. A successful build outputs only static files. Do not serve the project source directory or treat Vite's development/preview server as the public production server.

## Refresh research data

The source is read-only:

`/Users/nazmulhossain/Documents/ADD_thesis-main`

To regenerate the snapshot, use Python 3.11+ with NumPy and RDKit. Their versions used for the prepared snapshot are recorded in `public/downloads/provenance.json` and pinned in `requirements-data.txt`.

```powershell
python -m pip install -r requirements-data.txt
npm run prepare:data
```

Or specify another source checkout:

```powershell
python scripts/prepare_data.py --source 'C:\path\to\ADD_thesis'
```

The script:

1. Requires 113 rows in the audited snapshot and matches raw row order, SMILES, and targets across all four prediction CSVs. Repeated SMILES remain separate observations with stable row IDs.
2. Rejects non-finite values, invalid probabilities, inconsistent gating sums, mismatched metrics, and misaligned NPZ targets or molecule identities. It checks embedding shapes without publishing the embeddings.
3. Recalculates RMSE, MAE, and R² and checks each against the source summary with an absolute tolerance of `1e-5`.
4. Generates real 2D structure SVGs and deterministic ETKDGv3 conformers using seed 42. Available MMFF94 optimization is attempted for up to 100 iterations; convergence status is recorded. A failed embedding is marked unavailable, not replaced with random geometry.
5. Writes `src/research-data.json`, molecular assets, selected source downloads, and SHA-256 provenance inside this website directory. It never writes to the research repository.

Examples are selected deterministically: minimum fused absolute error, maximum fused absolute error, and greatest fused advantage over the best view-specific prediction on the same molecule. The first source row breaks ties. These examples are explanatory cases, not additional performance estimates.

Run the checks and rebuild after refreshing the data. Source versions and checksums establish artifact lineage; a Git revision alone does not establish a clean source checkout. If the evaluation set changes, explicitly update and review the snapshot checks rather than relaxing them silently.

## Saved atlas evidence and limitations

- The published metrics come from 113 saved ESOL test observations. Sixteen datasets are catalogued in the EDA notebook; this website does not claim sixteen evaluated datasets.
- The notebook reports an 80/10/10 Bemis–Murcko scaffold split. The split reconstructed from the pinned DeepChem CSV reproduces the 113 saved test records. The original training file is unavailable for byte comparison.
- The view-specific heads were jointly trained. They are not independent baseline models.
- The implemented sequence model is a character-level Transformer trained from scratch, not pretrained ChemBERTa. Computed ECFP4 fingerprints are not consumed by the current model.
- The geometric encoder uses fixed distance features. Its coordinate-update branch does not affect predictions. The notebook's best-checkpoint copy shares live parameter storage. The website documents these limits; it does not repair or retrain the model.
- Gating weights are routing allocations, not causal explanations. A separate cross-modal pathway also contributes to the final prediction.
- The 3D geometry is generated afresh for visualization. It is not recovered training geometry, and is not evidence of the original conformer's quality. Hydrogens are omitted from the view for clarity. The live model uses RDKit distance features. The saved atlas viewer uses separate illustrative conformers.
- No simulated inference, uncertainty intervals, significance claims, synthetic ablations, or unsupported leaderboard scores are displayed.
- The downloadable Markdown manuscript is an **unvalidated draft** containing unsupported tables and claims. It is intentionally labeled at the download. Relative figure links refer to the source repository and are not bundled.
- No reference-paper PDFs are redistributed. No authors or affiliations are inferred from incomplete source information.

## Live experimental comparison

Run `python scripts/prepare_esol.py` with RDKit installed to regenerate `backend/esol.json`. Supply `--csv path/to/delaney-processed.csv` to use a local copy. The script verifies the SHA-256 of the [pinned Delaney ESOL file](https://github.com/deepchem/deepchem/blob/108af2176a5f876c2df1df922baadb02d647c826/datasets/delaney-processed.csv). It uses the measured column, never the ESOL prediction column.

The 1,128 rows yield 1,117 canonical isomeric SMILES with RDKit 2026.09.3. The lookup runs after inference. A missing match means the dataset has no exact structure match. Where a structure has multiple records, select a source row to compare. Stereochemistry may be unresolved. The final Unified checkpoint was fitted on all eligible rows. An ESOL comparison may overlap training. The earlier atlas split does not apply to this checkpoint. The live model uses the submitted SMILES order, so alternative strings for the same compound can produce different estimates.

The UI and JSON compare the selected log10(mol/L) value with the Unified ESOL prediction. Concentrations in mg/mL equal 10 raised to logS times molecular mass in g/mol. The concentration gap is calculated after converting both values. See [backend documentation](backend/README.md) for the checkpoint and gate audit.

## Automatic deployment

Each push to `main` runs [Deploy TriBioNode](.github/workflows/deploy.yml). GitHub Actions verifies the encrypted graphs and schema before uploading the checkout. Vercel builds the frontend and FastAPI service together. After deployment, the job checks the public API for the exact commit, checkpoint, output names, gates and a reference paracetamol prediction. A failed post-deployment check marks the job failed. It does not roll back a live deployment.

The Vercel OIDC policy `tribionode-main-production` trusts this repository's push workflow on `main` for the TriBioNode project. GitHub stores only the project and team IDs as Actions variables. Keep `TRIBIONODE_MODEL_KEY` in Vercel production. See [model release preparation](backend/README.md#production-deployment) before changing the checkpoint. Refresh `scripts/unified.sha256` and the reference prediction in `scripts/check_production.py` for a deliberately changed model.

Production sends predictions to the same origin at `/api/predict`. Hosting only `dist/` omits inference. The site may query PubChem for compound names.

## Layout

- `src/App.tsx`: overview, explorer, architecture, and resources.
- `src/ResultsCharts.tsx`: SVG charts and accessible result tables; separate bundle.
- `src/ConformerViewer.tsx`: on-demand orthographic 3D viewer with pointer and keyboard rotation.
- `src/research.ts`: data types, formatting, search, and result exports.
- `scripts/prepare_data.py`: validation and asset preparation.
- `public/downloads/provenance.json`: source revision, checksums, and preparation details.
- `tests/website.spec.ts`: real-browser interaction, layout, and accessibility checks.

The reference site informed the introduction → interactive exploration → results → explanation flow. The TriBioNode layout, copy, molecular assets, icons, favicon, and social preview were created for this project. No reference-site branding or images are shipped.
