"""Recompute Fold 5 CIs from the server-side paired.npz without modifying tracked results."""

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

root = Path(__file__).resolve().parent
manifest = json.loads(
    (root.parents[1] / "rabbit-main/site/demo/assets/render_manifest.json").read_text(
        encoding="utf8"
    )
)
LANGUAGE_ROIS = manifest["roi_order"][:20]
layout = SimpleNamespace(
    roi_slices={name: slice(a, b) for name, a, b in manifest["roi_slices"]}
)
fold = json.loads((root / "moth_scores.json").read_text(encoding="utf8"))[4]
tags = fold["tags"]
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def boot(pred, truth, spans, layout, ref):
    # Circular moving blocks sampled independently by story, together across all signals.
    weights = np.zeros(pred.shape[-1], dtype=np.float32)
    for roi in LANGUAGE_ROIS:
        sl = layout.roi_slices[roi]
        weights[sl] = 1 / (len(LANGUAGE_ROIS) * len(weights[sl]))
    mask = weights > 0
    w = torch.tensor(weights[mask], device=dev)
    B = 10000
    results = {}
    for length in (10, 5, 20):
        rng = np.random.default_rng(282 + length)
        scores = torch.zeros(B + 1, 3, 2, device=dev, dtype=torch.float64)
        for name, a, b in spans:
            n = b - a
            starts = rng.integers(n, size=(B, (n + length - 1) // length))
            ix = ((starts[:, :, None] + np.arange(length)) % n).reshape(B, -1)[:, :n]
            counts = np.zeros((B + 1, n), np.float32)
            counts[0] = 1
            np.add.at(counts[1:], (np.arange(B)[:, None], ix), 1)
            c = torch.tensor(counts, device=dev)
            z = torch.tensor(
                np.concatenate([pred[:, a:b], truth[:, a:b]])[:, :, mask],
                device=dev,
                dtype=torch.float32,
            )
            z = z - z.mean(1, keepdim=True)
            for start in range(0, B + 1, 256):
                h = c[start : start + 256]
                mu = (h @ z) / n
                var = ((h @ z.square()) / n - mu.square()).clamp_min_(0)
                for i in range(3):
                    for j in range(2):
                        cov = (h @ (z[i] * z[3 + j])) / n - mu[i] * mu[3 + j]
                        den = (var[i] * var[3 + j]).sqrt()
                        r = torch.where(den > 1e-16, cov / den, 0.0)
                        scores[start : start + 256, i, j] += (r @ w).double() / len(
                            spans
                        )
        arr = scores.cpu().numpy()
        assert np.allclose(arr[0], ref, atol=2e-5), (arr[0], ref)
        avg = arr.mean(2)
        for i in (0, 1):
            dif = avg[:, 2] - avg[:, i]
            results[f"{length}TR_vs_{tags[i]}"] = {
                "delta": float(dif[0]),
                "ci95": np.quantile(dif[1:], [0.025, 0.975]).tolist(),
                "ci975": np.quantile(dif[1:], [0.0125, 0.9875]).tolist(),
            }

    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paired", type=Path)
    args = parser.parse_args()
    with np.load(args.paired, allow_pickle=False) as z:
        pred, truth = z["pred"], z["truth"]
    shape = (fold["spans"][-1][-1], manifest["flat_dim"])
    if pred.shape != (3, *shape) or truth.shape != (2, *shape):
        raise ValueError(
            "Expected Fold 5 predictions and targets in the documented order"
        )
    print(
        json.dumps(
            boot(pred, truth, fold["spans"], layout, fold["r"]),
            indent=2,
            allow_nan=False,
        )
    )
