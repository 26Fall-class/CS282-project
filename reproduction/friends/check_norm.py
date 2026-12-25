import os
import time
from pathlib import Path

import numpy as np
import torch
from transformers import Wav2Vec2Processor

p = Wav2Vec2Processor.from_pretrained(
    os.environ["W2V_DIR"], return_tensors="pt", return_attention_mask=True
)
x = np.load(Path(os.environ["RABBIT_AUDIO_ROOT"]) / "s2/friends_s02e01b.npy")[
    : 166880 * 8
].reshape(8, -1)
t = time.time()
ref = np.stack(
    [
        p(torch.from_numpy(v), return_tensors="pt", sampling_rate=16000)
        .input_values[0]
        .numpy()
        for v in x
    ]
)
print("slow", time.time() - t)
t = time.time()
y = (x - x.mean(1, keepdims=True)) / np.sqrt(x.var(1, keepdims=True) + 1e-7)
print("fast", time.time() - t, "max diff", abs(y - ref).max())
np.testing.assert_array_equal(y, ref)
