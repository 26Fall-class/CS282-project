import json
import os
from pathlib import Path

import numpy as np
import onnxruntime as ort
from rabbit.data.friends import (
    _align_wav_for_friends,
    build_clip_audio_path,
    load_audio,
    make_delayed,
)

out = Path("audio")
out.mkdir(exist_ok=True)
opt = ort.SessionOptions()
opt.intra_op_num_threads = 4
sess = ort.InferenceSession(
    os.environ["RABBIT_ONNX"], opt, providers=["CPUExecutionProvider"]
)
names = ["s01_e02_a", "s02_e01_b", "s03_e01_a", "s04_e23_c", "s05_e23_d", "s06_e24_c"]
inputs = []
for clip in names:
    wav = load_audio(build_clip_audio_path(os.environ["RABBIT_AUDIO_ROOT"], clip))
    aligned = _align_wav_for_friends(wav, int(len(wav) / 23840), tr_len=1.49, sr=16000)
    inputs.append(make_delayed(aligned, list(range(7)))[10].numpy().copy())
x = np.stack(inputs).reshape(len(names), -1)
assert x.shape == (6, 166880)
y = sess.run(None, {"input_wav": x})[0]
assert y.shape == (6, 41394) and np.isfinite(y).all() and (y.std(1) > 0).all()
np.save(out / "smoke_predictions.npy", y)
info = dict(
    test="audio only, TR index 10, no fMRI scores",
    clips=names,
    input_shape=x.shape,
    output_shape=y.shape,
    sd=y.std(1).tolist(),
)
print(info)
(out / "smoke.json").write_text(json.dumps(info, indent=2))
