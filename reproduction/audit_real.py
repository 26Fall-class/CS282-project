"""Run from the data root. Inventory and aggregate existing results only."""
import json
import re
import hashlib
from pathlib import Path
from collections import Counter
import numpy as np
import nibabel as nib

here = Path(__file__).resolve().parent
results = here.parent / "rabbit_innovations/results_json"
out = here / "evidence"
out.mkdir(exist_ok=True)


def digest(p):
    with open(p, 'rb') as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def save(name, data):
    (out / name).write_text(json.dumps(data, indent=2, allow_nan=False) + '\n')


def archive():
    def read(path):
        return json.loads((results / path).read_text())
    data = read("exp1_pt_uds/metrics_all.json")
    rows = {}
    for model, v in data.items():
        if not isinstance(v, dict) or "moth" not in v:
            continue
        m = v["moth"]["unseen_moth2"]
        n = v["narratives_21styear"]
        r = n["native_shift2"]["r_group"]
        assert n["native_shift2"]["shift"] == 2
        assert np.isclose(m["lang20_r"], np.mean(list(m["per_subject_lang20"].values())))
        rows[model] = dict(**m["per_subject_lang20"], unseen=m["lang20_r"],
                           seen=v["moth"]["seen_train8"]["lang20_r"],
                           fixed=r["lang20_r"], higher_fixed=r["higher_r"],
                           oracle=n["r_group"]["lang20_r"], shift=n["best_shift"],
                           higher_oracle=n["r_group"]["higher_r"],
                           warm_frames=v.get("train", {}).get("warm_delta_frames"))
        if "narratives_21styear_alpha_sweep" in v:
            rows[model]["fixed_by_alpha"] = {
                k: a["native_shift2"]["r_group"]["lang20_r"]
                for k,a in v["narratives_21styear_alpha_sweep"].items()}
    few = read("narratives_21styear_eval/fewshot_appE2.json")
    joint = read("moth_ft_joint10/metrics.json")
    save("archived.json", dict(
        hashes={p.relative_to(results).as_posix():digest(p) for p in results.glob("*/*.json")},
        exp1=rows, joint10={k:joint[k]["_lang20"] for k in ("zero_shot_r_group","joint_r_group")},
        fewshot={m:{k:v["lang20_r"] for k,v in few[m].items()} for m in ("friends_pt","moth_joint10")}))


def inventory():
    root = Path("cneuromod.all/friends")
    inv = {}
    runs = []
    for sub in sorted((root/"fmriprep").glob("sub-??")):
        files = sorted(sub.glob("ses-*/func/*_bold.dtseries.nii"))
        tags = [re.search("task-([^_]+)",p.name)[1] for p in files]
        runs.extend(p.relative_to(root).as_posix() for p in files)
        mni = list(sub.glob("ses-*/func/*space-MNI*desc-preproc_bold.nii.gz"))
        available = [p for p in files if p.stat().st_size > 1024]
        inv[sub.name] = dict(runs=len(files), tasks=len(set(tags)), seasons=Counter(t[:3] for t in tags),
            cifti_large=len(available), mni_runs=len(mni), mni_large=sum(p.stat().st_size>1024 for p in mni))
        if not available:
            assert all(p.read_bytes().startswith(b"/annex/objects/") for p in files)
            continue
        sample = available[0]
        img = nib.load(sample)
        x = np.asarray(img.dataobj[:3])
        assert np.isfinite(x).all() and x.std() > 0
        inv[sub.name].update(sample=sample.name, shape=img.shape, tr=img.header.get_axis(0).step,
            minimum_bytes=min(p.stat().st_size for p in files), sample_hash=digest(sample))
    (out/"friends_runs.txt").write_text("\n".join(runs)+"\n")
    files = Counter(p.suffix.lower() for p in root.rglob("*") if p.is_file())
    moth = Path("moth inconsistency/derivatives/preprocessed_data")
    save("inventory.json",dict(friends=inv, friends_formats={k:files["."+k] for k in
        "mp3 mp4 wav flac m4a mkv npy npz gii".split()},
        moth_hf5={p.name:len(list(p.glob("*.hf5"))) for p in sorted(moth.glob("UTS*"))},
        narratives_runs=len(list(Path("21styear_Narratives").glob("sub-*/func/*21styear*bold.nii.gz")))))


if __name__ == "__main__":
    archive()
    inventory()
