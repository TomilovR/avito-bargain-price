"""Переводит веса JointSpanModel в bf16 (около 285 МБ вместо ~600 МБ) и пакует в .zip для GitHub Release.

Пример:
    python scripts/export_bf16.py --src runs/joint_numhint_full_s42/best --out-root runs/release_bf16
"""
import argparse
import shutil
import zipfile
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent


def export_one(src: Path, dst: Path, make_zip: bool = True):
    dst.mkdir(parents=True, exist_ok=True)
    for fname in ("config.json", "joint_meta.json", "tokenizer.json", "tokenizer_config.json"):
        f = src / fname
        if f.exists():
            shutil.copy2(f, dst / fname)

    sd = torch.load(src / "joint_model.pt", map_location="cpu", weights_only=True)
    sd_bf16 = {k: (v.to(torch.bfloat16) if v.is_floating_point() else v) for k, v in sd.items()}
    out_pt = dst / "joint_model.pt"
    torch.save(sd_bf16, out_pt)

    orig_mb = (src / "joint_model.pt").stat().st_size / (1024 * 1024)
    new_mb = out_pt.stat().st_size / (1024 * 1024)
    print(f"Exported {src.parent.name}: {orig_mb:.1f} MB -> {new_mb:.1f} MB (bf16) -> {dst}", flush=True)

    if make_zip:
        zip_path = dst.with_suffix(".zip")
        with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_STORED) as zf:
            for f in sorted(dst.iterdir()):
                if f.is_file():
                    zf.write(f, arcname=f"{dst.name}/{f.name}")
        zmb = zip_path.stat().st_size / (1024 * 1024)
        print(f"  packed zip: {zip_path.name} ({zmb:.1f} MB)", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", nargs="+", required=True)
    ap.add_argument("--out-root", default="runs/release_bf16")
    ap.add_argument("--no-zip", action="store_true")
    a = ap.parse_args()

    out_root = Path(a.out_root)
    if not out_root.is_absolute():
        out_root = ROOT / out_root

    for s in a.src:
        sp = Path(s)
        if not sp.is_absolute():
            sp = ROOT / sp
        name = sp.parent.name + "_bf16"
        export_one(sp, out_root / name, make_zip=(not a.no_zip))


if __name__ == "__main__":
    main()
