"""Compare gate settings on saved test features. Does not update any weights."""
import csv
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))
from model_architecture import TriBioNodeV2Model


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


@torch.inference_mode()
def audit(folder):
    torch.set_num_threads(1)
    state = torch.load(ROOT / "backend/model.pt", map_location="cpu", weights_only=True)
    model = TriBioNodeV2Model(**state["config"])
    model.load_state_dict(state["model_state_dict"])
    model.eval()
    fused = read(folder / "tribionode_fused_predictions.csv")
    assert len(fused) == 113
    inputs = [row["smiles"] for row in fused]
    target = np.array([float(row["target_true"]) for row in fused])
    with np.load(folder / "multiview_embeddings.npz") as saved:
        assert inputs == saved["smiles"].tolist()
        np.testing.assert_allclose(target, saved["targets"].flatten(), atol=1e-6)
        views = [torch.from_numpy(saved[f"h_v{i}"]) for i in range(1, 4)]
        gates = model.gating(*views)
        np.testing.assert_allclose(gates.numpy(), saved["gate_weights"], atol=1e-5)
        np.testing.assert_allclose(gates.numpy(), [[float(r[f"gate_w_v{i}"]) for i in range(1,4)] for r in fused], atol=1e-5)
        np.testing.assert_allclose(gates.sum(1).numpy(), 1, atol=1e-6)
        assert gates.min() >= 0
        cross = model.fusion(*views)
        def combined(weights):
            gated = (torch.stack(views, 1) * weights.unsqueeze(-1)).sum(1)
            return torch.cat([gated, cross], dim=1)
        np.testing.assert_allclose(combined(gates).numpy(), saved["h_fused"], atol=1e-5)
    errors = []
    for i, h in enumerate(views, 1):
        records = read(folder / f"view{i}_predictions_and_metrics.csv")
        assert inputs == [r["smiles"] for r in records]
        np.testing.assert_allclose(target, [float(r["target_true"]) for r in records], atol=1e-6)
        pred = np.array([float(r[f"pred_view{i}"]) for r in records])
        np.testing.assert_allclose(getattr(model, f"head_v{i}")(h).flatten().numpy(), pred, atol=1e-5)
        errors.append(np.abs(pred - target))
    print("Mean weights:", gates.mean(0).tolist())
    print("Highest weight:", np.bincount(gates.argmax(1).numpy(), minlength=3))
    print("Closest head:", np.bincount(np.argmin(errors, axis=0), minlength=3))
    for label, weights in [("learned", gates), ("equal", torch.full_like(gates, 1/3))]:
        pred = model.pred_mlp(combined(weights)).flatten().numpy()
        if label == "learned":
            np.testing.assert_allclose(pred, [float(r["pred_fused"]) for r in fused], atol=1e-5)
        diff = pred - target
        print(label, "RMSE", np.sqrt(np.mean(diff**2)), "MAE", np.mean(abs(diff)),
              "R2", 1 - np.sum(diff**2) / np.sum((target-target.mean())**2))


if __name__ == "__main__":
    audit(Path(sys.argv[1]))
