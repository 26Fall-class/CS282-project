"""Fixed-shift Exp1-style evaluation. Input BOLD must be independently registered to the official layout."""
import argparse
import json
from pathlib import Path

import torch
import numpy as np
import nibabel as nib
import soundfile as sf
import soxr

from audit_real import digest
from moth_cpu import forward, build_pt_model
from rabbit.eval.audio_align import align_wav_to_trs_eval, resample_fmri_to_target_tr
from rabbit.eval.metrics import correlation_4fold
from rabbit.inference.audio import make_delayed

subs = ["sub-249","sub-254","sub-255","sub-256","sub-257"]
root = Path("21styear_Narratives")
shift = 2


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser()
    opt = p.add_mutually_exclusive_group(required=True)
    opt.add_argument("--smoke", action="store_true")
    opt.add_argument("--cache",type=Path)
    p.add_argument("--out",type=Path,required=True)
    args = p.parse_args()
    files = [root/s/"func"/f"{s}_task-21styear_bold.nii.gz" for s in subs]
    shapes = [nib.load(f).shape for f in files]
    assert all(v[-1]==2249 for v in shapes)
    src = np.arange(2249)*1.5
    _,grid = resample_fmri_to_target_tr(np.zeros((2249,1)),src,0.,1.49)
    wav_path = root/"stimuli/21styear_audio.wav"
    wav,sr = sf.read(wav_path,dtype="float32")
    if wav.ndim>1:
        wav = wav.mean(1)
    wav = torch.from_numpy(soxr.resample(wav,sr,16000,quality="HQ"))
    windows = align_wav_to_trs_eval(wav, grid, 1.49)
    x = make_delayed(windows,range(7))[10:-9]
    report = dict(raw_shapes=dict(zip(subs,shapes)),audio_hash=digest(wav_path),windows=list(x.shape),
                  model_sha256=digest("local_model/model.pt"),mode="audio_only" if args.smoke else "fixed2")
    if args.smoke:
        x = x[:16]
    else:
        paths = [args.cache/f"{s}_41394.npy" for s in subs]
        targets = [np.load(path,mmap_mode="r") for path in paths]
        if any(y.shape!=(2249,41394) or not np.isfinite(y).all() for y in targets):
            raise ValueError("Expected finite, registered 2249 x 41394 arrays")
        report["target_hashes"] = {s:digest(f) for s,f in zip(subs,paths)}
    args.out.mkdir(exist_ok=False)
    model,layout = build_pt_model(Path("local_model/model.pt"))
    pred = np.concatenate([forward(model,b.numpy()) for b in x.split(8)])
    assert np.isfinite(pred).all()
    np.save(args.out/"prediction.npy",pred)
    report["shape"] = list(pred.shape)
    if not args.smoke:
        report.update(shift=shift,valid_TR=len(x)-shift)
        results = {s:{} for s in [*subs,"group"]}
        for roi,sl in layout.roi_slices.items():
            raw = [y[:,sl].astype(np.float32) for y in targets]
            for key,y in zip(results,raw+[np.mean(raw,axis=0)]):
                target,_ = resample_fmri_to_target_tr(y,src,0.,1.49)
                results[key][roi] = float(correlation_4fold(pred[:-shift,sl],target[10+shift:-9]).mean())
        report["roi"] = results
        report["lang20"] = {s:np.mean(list(row.values())[:20]) for s,row in results.items()}
    print(report.get("lang20",report))
    (args.out/"report.json").write_text(json.dumps(report,indent=2,allow_nan=False))


if __name__=="__main__":
    main()
