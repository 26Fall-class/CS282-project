"""Fit ROI bases using only selected Friends training clips."""
import numpy as np


def build(manifest, train, dest, rank=100):
    from sklearn.utils.extmath import randomized_svd
    groups = ["average"] + ["sub-" + s for s in manifest.subjects]
    output = {g: {} for g in groups}
    for roi in manifest.roi_names:
        mean = None
        for group in groups[1:] + ["average"]:
            if group != "average":
                blocks = []
                for clip in train:
                    with np.load(manifest.roi_dir / group / (clip + ".npz")) as data:
                        blocks.append(data[roi][10:-9].astype(np.float32))
                x = np.concatenate(blocks)
                del blocks
                if mean is None:
                    mean = np.zeros_like(x)
                mean += x / len(manifest.subjects)
            else:
                x = mean
            if min(len(x)-1, x.shape[1]) < rank or not np.isfinite(x).all():
                raise ValueError(f"Invalid training matrix for {group}/{roi}: {x.shape}")
            x -= x.mean(0)
            _, _, vt = randomized_svd(x, n_components=rank, random_state=0)
            output[group][roi + "_bases"] = vt
    for group, arrays in output.items():
        (dest/group).mkdir(parents=True)
        np.savez(dest/group/"pca_bases.npz", **arrays)
