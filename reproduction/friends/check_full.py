"""Exercise the P3 microbatch and LoRA unfreeze paths using P2 training data only."""

import json
from pathlib import Path

import torch
import train_full as f
import yaml

torch.manual_seed(122)
cfg = yaml.safe_load(Path("p2/config.yaml").read_text())
f.cfg = cfg
d = cfg["data"]
f.m = f.FriendsClipManifest.discover(
    d["fmri_dir"], d["audio_dir"], d["subjects"], d["roi_names"]
)
key = d["train_clips"][0]
model = f.build_rabbit_from_config(cfg)
sample = f.fetch(key)
for i in [0, 100, 200]:
    original = f.FriendsClipDataset(
        key, f.m, processor=model.backbone.processor, **cfg["temporal"]
    )
    from rabbit.data.friends import (
        _align_wav_for_friends,
        build_clip_audio_path,
        load_audio,
        make_delayed,
    )

    a = load_audio(build_clip_audio_path(d["audio_dir"], key))
    raw = make_delayed(
        _align_wav_for_friends(a, sample.n_TRs_per_subject + 19, 1.49), list(range(7))
    )[10 + i]
    ref = model.backbone.processor(
        raw, return_tensors="pt", sampling_rate=16000
    ).input_values[0]
    torch.testing.assert_close(ref, sample.delayed_wav[i], rtol=1e-6, atol=1e-6)
sample.fmri_data = sample.fmri_data[:33]
sample.subj_idx = sample.subj_idx[:33]
tc = f.TrainConfig(
    num_epochs=4, batch_size=256, save_dir=Path("smoke"), exp_name="train"
)
trainer = f.FiveTrainer(model, [key], [], lambda _: sample, tc, device="cuda")
assert not any(p.requires_grad for p in model.backbone.parameters())
trainer._set_backbone_trainable(True)
params = [n for n, p in model.backbone.named_parameters() if p.requires_grad]
assert params and all("lora_" in n for n in params)
loss, reg, n = trainer._train_epoch(3)
assert n == 33 and torch.isfinite(torch.tensor([loss, reg])).all()
rec = dict(
    clip=key,
    loss=loss,
    reg=reg,
    samples=n,
    trainable_lora_tensors=len(params),
    peak_gib=torch.cuda.max_memory_allocated() / 2**30,
)
print("VERIFIED", rec)
Path("trainer_verified").write_text(json.dumps(rec, indent=2))
