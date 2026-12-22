"""Convert ``rabbit_fp32.onnx`` into a native PyTorch ``RABBiT`` checkpoint.

Extracts all 448 ONNX initializers (backbone, temporal decoder, and
shared+deviation ROI readouts) into a strict-loadable PyTorch ``.pt``
checkpoint, along with extracted ``Friends_Templates_fs6`` PCA basis files
and a matching YAML config (``lora.rank: 0``, since LoRA weights are merged
in the ONNX export).
"""
from __future__ import annotations

import argparse
from collections import OrderedDict
from pathlib import Path
import re

import numpy as np
import onnx
from onnx import numpy_helper
import torch
import torch.nn as nn
from transformers import Wav2Vec2Config, Wav2Vec2Model, Wav2Vec2Processor

from rabbit.model.roi_layout import FS6_ROI_DIMS
from rabbit.model import RABBiT, build_flat_roi_layout


class OfflineWav2Vec2Backbone(nn.Module):
    """Offline-constructible SpeechBackbone drop-in for wav2vec2-base-960h."""

    def __init__(self, sampling_rate: int = 16_000) -> None:
        super().__init__()
        self.model_name = "facebook/wav2vec2-base-960h"
        self.sampling_rate = sampling_rate
        self.is_wavlm = False
        cfg = Wav2Vec2Config(
            hidden_size=768,
            num_hidden_layers=12,
            num_attention_heads=12,
            intermediate_size=3072,
            feat_extract_norm="group",
            feat_extract_activation="gelu",
            conv_dim=(512, 512, 512, 512, 512, 512, 512),
            conv_stride=(5, 2, 2, 2, 2, 2, 2),
            conv_kernel=(10, 3, 3, 3, 3, 2, 2),
            num_conv_pos_embeddings=128,
            num_conv_pos_embedding_groups=16,
            layer_norm_eps=1e-5,
            do_stable_layer_norm=False,
        )
        self.backbone = Wav2Vec2Model(cfg)
        self.backbone.freeze_feature_encoder()
        self.hidden_size = cfg.hidden_size
        self._feat_lengths_fn = self.backbone._get_feat_extract_output_lengths
        self._feature_attn_mask_fn = self.backbone._get_feature_vector_attention_mask
        self.processor = None

    def forward(self, input_values: torch.Tensor, attention_mask=None):
        out = self.backbone(
            input_values=input_values,
            attention_mask=attention_mask,
            return_dict=True,
        )
        hidden_states = out.last_hidden_state
        feature_attention_mask = None
        if attention_mask is not None:
            feature_attention_mask = self._feature_attn_mask_fn(
                hidden_states.shape[1], attention_mask
            )
        return hidden_states, feature_attention_mask


def convert(onnx_path: Path, out_ckpt: Path, out_bases_dir: Path, out_cfg: Path) -> None:
    model_onnx = onnx.load(str(onnx_path))
    inits = {i.name: numpy_helper.to_array(i) for i in model_onnx.graph.initializer}
    used_inits: set[str] = set()

    roi_layout = build_flat_roi_layout(FS6_ROI_DIMS)
    roi_bases = OrderedDict()
    dev_roi_bases = {}
    for roi in roi_layout.roi_names:
        bs = torch.from_numpy(inits[f"model.roi_readouts.{roi}.bases_shared"].copy())
        bd = torch.from_numpy(inits[f"model.roi_readouts.{roi}.bases_dev"].copy())
        roi_bases[roi] = bs
        dev_roi_bases[roi] = [bd[s].clone() for s in range(bd.shape[0])]

    backbone = OfflineWav2Vec2Backbone()
    model = RABBiT(
        readout_type="shared_deviation",
        backbone=backbone,
        roi_layout=roi_layout,
        hidden_dim=256,
        nhead=8,
        num_layers=2,
        dim_feedforward=1024,
        dropout=0.1,
        position_embedding="sine",
        max_positions=4096,
        query_init_std=0.05,
        use_self_attention=True,
        readout_bias=True,
        roi_bases=roi_bases,
        dev_roi_bases=dev_roi_bases,
        uniform_dev_bias_rois=[
            "angular_gyrus_lh", "angular_gyrus_rh",
            "supramarginal_lh", "supramarginal_rh",
            "ifg_lh", "ifg_rh",
            "mfg_dlpfc_lh", "mfg_dlpfc_rh",
        ],
    )

    sd: dict[str, torch.Tensor] = {}

    # 1. Direct named initializers: `model.<key>`
    for name, arr in inits.items():
        if name.startswith("model."):
            pt_key = name[len("model."):]
            sd[pt_key] = torch.from_numpy(arr.copy())
            used_inits.add(name)

    # 2. Unnamed `onnx::` initializers mapped by consuming node
    dec_attn_w: dict[tuple[int, str], dict[int, torch.Tensor]] = {}
    dec_attn_b: dict[tuple[int, str], dict[int, torch.Tensor]] = {}

    for node in model_onnx.graph.node:
        for inp in node.input:
            if inp not in inits or not inp.startswith("onnx::"):
                continue
            arr = inits[inp]
            nname = node.name
            used_inits.add(inp)

            if nname == "/model/backbone/backbone/feature_extractor/conv_layers.0/layer_norm/Mul":
                sd["backbone.backbone.feature_extractor.conv_layers.0.layer_norm.weight"] = (
                    torch.from_numpy(arr.squeeze().copy())
                )
            elif nname == "/model/backbone/backbone/feature_extractor/conv_layers.0/layer_norm/Add":
                sd["backbone.backbone.feature_extractor.conv_layers.0.layer_norm.bias"] = (
                    torch.from_numpy(arr.squeeze().copy())
                )
            elif nname == "/model/backbone/backbone/feature_projection/projection/MatMul":
                sd["backbone.backbone.feature_projection.projection.weight"] = (
                    torch.from_numpy(arr.T.copy())
                )
            elif nname == "/model/backbone/backbone/encoder/pos_conv_embed/conv/Conv":
                w = torch.from_numpy(arr.copy())  # (768, 48, 128)
                g = torch.sqrt(torch.sum(w * w, dim=(0, 1), keepdim=True))  # (1, 1, 128)
                sd["backbone.backbone.encoder.pos_conv_embed.conv.parametrizations.weight.original0"] = g
                sd["backbone.backbone.encoder.pos_conv_embed.conv.parametrizations.weight.original1"] = w
            elif "/model/backbone/backbone/encoder/layers." in nname and node.op_type == "MatMul":
                m = re.match(
                    r"/model/backbone/backbone/encoder/layers\.(\d+)/(attention|feed_forward)/([^/]+)/MatMul$",
                    nname,
                )
                if not m:
                    raise ValueError(f"Unmatched backbone MatMul node: {nname}")
                layer_idx, block, proj = m.groups()
                sd[f"backbone.backbone.encoder.layers.{layer_idx}.{block}.{proj}.weight"] = (
                    torch.from_numpy(arr.T.copy())
                )
            elif nname == "/model/input_proj/MatMul":
                sd["input_proj.weight"] = torch.from_numpy(arr.T.copy())
            elif nname == "/model/decoder/Expand":
                sd["query_embed.weight"] = torch.from_numpy(arr.squeeze(0).copy())
            elif "/model/decoder/layers." in nname and ("self_attn" in nname or "cross_attn" in nname):
                m = re.match(
                    r"/model/decoder/layers\.(\d+)/(self_attn|cross_attn)/(MatMul|Add)(?:_(\d+))?$",
                    nname,
                )
                if not m:
                    raise ValueError(f"Unmatched decoder attn node: {nname}")
                layer_idx, attn_kind, op, idx_str = int(m.group(1)), m.group(2), m.group(3), m.group(4)
                slot = 0 if idx_str is None else int(idx_str)
                if op == "MatMul":
                    dec_attn_w.setdefault((layer_idx, attn_kind), {})[slot] = torch.from_numpy(arr.T.copy())
                else:
                    dec_attn_b.setdefault((layer_idx, attn_kind), {})[slot] = torch.from_numpy(arr.copy())
            elif "/model/decoder/layers." in nname and "/ffn/" in nname and node.op_type == "MatMul":
                m = re.match(r"/model/decoder/layers\.(\d+)/ffn/ffn\.(\d+)/MatMul$", nname)
                if not m:
                    raise ValueError(f"Unmatched decoder FFN node: {nname}")
                layer_idx, ffn_idx = m.groups()
                sd[f"decoder.layers.{layer_idx}.ffn.{ffn_idx}.weight"] = torch.from_numpy(arr.T.copy())
            else:
                raise ValueError(f"Unhandled ONNX initializer {inp} at node {nname} ({node.op_type})")

    for (layer_idx, attn_kind), parts in dec_attn_w.items():
        assert sorted(parts.keys()) == [0, 1, 2], f"Missing QKV weights for {(layer_idx, attn_kind)}: {parts.keys()}"
        sd[f"decoder.layers.{layer_idx}.{attn_kind}.in_proj_weight"] = torch.cat(
            [parts[0], parts[1], parts[2]], dim=0
        )
    for (layer_idx, attn_kind), parts in dec_attn_b.items():
        assert sorted(parts.keys()) == [0, 1, 2], f"Missing QKV biases for {(layer_idx, attn_kind)}: {parts.keys()}"
        sd[f"decoder.layers.{layer_idx}.{attn_kind}.in_proj_bias"] = torch.cat(
            [parts[0], parts[1], parts[2]], dim=0
        )

    sd["backbone.backbone.masked_spec_embed"] = model.backbone.backbone.masked_spec_embed.detach().clone()

    # 3. Anchor init buffers (identical to trained bases so state_dict is strict)
    for roi in roi_layout.roi_names:
        sd[f"roi_readouts.{roi}._shared_init"] = sd[f"roi_readouts.{roi}.bases_shared"].clone()
        sd[f"roi_readouts.{roi}._dev_init"] = sd[f"roi_readouts.{roi}.bases_dev"].clone()

    unused = set(inits.keys()) - used_inits
    if unused:
        raise RuntimeError(f"Unconsumed ONNX initializers ({len(unused)}): {sorted(unused)[:10]}")

    missing, unexpected = model.load_state_dict(sd, strict=False)
    if missing or unexpected:
        raise RuntimeError(f"State dict mismatch! missing={missing}, unexpected={unexpected}")
    # Also test strict=True load
    model.load_state_dict(sd, strict=True)

    out_ckpt.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model": model.state_dict(),
            "rabbit_version": "0.1",
            "readout_type": "shared_deviation",
            "roi_names": list(roi_layout.roi_names),
            "lora_rank": 0,
            "source_onnx": str(onnx_path),
        },
        out_ckpt,
    )
    print(f"Saved PyTorch checkpoint: {out_ckpt} ({out_ckpt.stat().st_size / 1e6:.2f} MB)")
    print(f"Verified strict=True load_state_dict across {len(sd)} tensors (all {len(inits)} ONNX initializers consumed).")

    # 4. Save extracted PCA bases directory for config-driven loading if needed
    avg_dir = out_bases_dir / "average"
    avg_dir.mkdir(parents=True, exist_ok=True)
    np.savez(avg_dir / "pca_bases.npz", **{r: roi_bases[r].numpy() for r in roi_layout.roi_names})
    for s_idx in range(6):
        sub_dir = out_bases_dir / f"sub-0{s_idx+1}"
        sub_dir.mkdir(parents=True, exist_ok=True)
        np.savez(sub_dir / "pca_bases.npz", **{r: dev_roi_bases[r][s_idx].numpy() for r in roi_layout.roi_names})

    # 5. Save matching YAML config (lora.rank: 0)
    src_yaml = Path(__file__).resolve().parents[1] / "configs" / "friends_shared_dev.yaml"
    if not src_yaml.exists():
        src_yaml = Path(__file__).resolve().parents[2] / "rabbit-main/configs/friends_shared_dev.yaml"
    out_cfg.parent.mkdir(parents=True, exist_ok=True)
    yaml_txt = src_yaml.read_text()
    yaml_txt = yaml_txt.replace("  rank: 16", "  rank: 0")
    yaml_txt = yaml_txt.replace("  alpha: 32", "  alpha: 0")
    yaml_txt = yaml_txt.replace(
        "  bases_dir: ${RABBIT_BASES_DIR:./data/Friends_Templates_fs6}",
        f"  bases_dir: ${{RABBIT_BASES_DIR:{out_bases_dir}}}",
    )
    out_cfg.write_text(yaml_txt)
    print(f"Saved matching config: {out_cfg}")
    print(f"Saved extracted bases: {out_bases_dir}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--onnx", type=Path, default=Path("/data/public/CS282_26Fall/models/rabbit_fp32.onnx"))
    p.add_argument("--out-ckpt", type=Path, default=Path("checkpoints/rabbit_from_onnx.pt"))
    p.add_argument("--out-bases-dir", type=Path, default=Path("checkpoints/Friends_Templates_fs6"))
    p.add_argument("--out-cfg", type=Path, default=Path("configs/friends_shared_dev_from_onnx.yaml"))
    args = p.parse_args()
    convert(args.onnx, args.out_ckpt, args.out_bases_dir, args.out_cfg)
