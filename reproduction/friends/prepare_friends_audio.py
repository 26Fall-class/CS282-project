"""Extract Friends season 1-6 audio with ffmpeg."""

import argparse
import hashlib
import re
import shutil
import subprocess
from pathlib import Path

import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source",
        type=Path,
        required=True,
    )
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--check-only", action="store_true")
    parser.add_argument("--ffmpeg", default=shutil.which("ffmpeg"))
    args = parser.parse_args()
    clips = sorted(args.source.glob("s[1-6]/*.mkv"))
    assert len(clips) == 292, f"Expected 292 clips in {args.source}, found {len(clips)}"
    mapping = ["source\taudio\troi_name\tloader_ab"]
    for src in clips:
        match = re.fullmatch(r"friends_s(0[1-6])e(\d{2})([abcd])", src.stem)
        if not match or src.parent.name != f"s{int(match[1])}":
            raise ValueError(src)
        with src.open("rb") as f:
            head = f.read(65536)
        if not head.startswith(bytes.fromhex("1a45dfa3")) or b"A_MPEG/L3" not in head:
            raise ValueError(f"Expected Matroska with MP3 audio: {src}")
        rel = src.relative_to(args.source)
        roi = f"s{match[1]}_e{match[2]}_{match[3]}.npz"
        mapping.append(
            f"{rel.as_posix()}\t{rel.with_suffix('.npy').as_posix()}\t{roi}\t{match[3] in 'ab'}"
        )
    print(
        f"{len(clips)} clips, {sum(x.endswith('False') for x in mapping)} require c/d loader support"
    )
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "mapping.tsv").write_text(
        "\n".join(mapping) + "\n", encoding="utf-8", newline="\n"
    )
    if args.check_only:
        return
    ffmpeg = args.ffmpeg
    if not ffmpeg:
        import imageio_ffmpeg

        ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    hashes = []
    for i, src in enumerate(clips, 1):
        dst = args.out / src.relative_to(args.source).with_suffix(".npy")
        dst.parent.mkdir(exist_ok=True)
        if dst.exists():
            x = np.load(dst, allow_pickle=False)
        else:
            raw = subprocess.check_output(
                [
                    ffmpeg,
                    "-nostdin",
                    "-v",
                    "error",
                    "-xerror",
                    "-i",
                    str(src),
                    "-map",
                    "0:a:0",
                    "-vn",
                    "-ac",
                    "1",
                    "-ar",
                    "16000",
                    "-f",
                    "f32le",
                    "pipe:1",
                ]
            )
            x = np.frombuffer(raw, dtype="<f4")
        if (
            x.ndim != 1
            or x.dtype != np.float32
            or x.size < 16000
            or not np.isfinite(x).all()
            or x.std() == 0
        ):
            raise ValueError(f"Invalid audio: {dst}")
        if not dst.exists():
            temp = dst.with_suffix(".tmp.npy")
            np.save(temp, x, allow_pickle=False)
            temp.replace(dst)
        hashes.append(
            hashlib.sha256(dst.read_bytes()).hexdigest()
            + "  "
            + dst.relative_to(args.out).as_posix()
        )
        print(f"{i}/{len(clips)} {dst.name} {len(x) / 16000:.3f}s", flush=True)
    (args.out / "SHA256SUMS").write_text(
        "\n".join(hashes) + "\n", encoding="ascii", newline="\n"
    )


if __name__ == "__main__":
    main()
