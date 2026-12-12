"""Запуск финального пайплайна: 3 сида RuModernBERT Joint Span + num_hint.

Инференс из готовых bf16-чекпоинтов (~25 с на GPU):
    python run_pipeline.py --mode infer --ckpt-dirs runs/release_bf16/joint_numhint_full_s42_bf16 runs/release_bf16/joint_numhint_full_s102_bf16 runs/release_bf16/joint_numhint_full_s202_bf16

Полное переобучение 3 сидов на train + val и сборка answer.csv (~110 мин на RTX 4060):
    python run_pipeline.py --mode train --seeds 42 102 202
"""
import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def run_cmd(cmd: list):
    print("\n>>>", " ".join(str(x) for x in cmd), flush=True)
    res = subprocess.run([str(x) for x in cmd], cwd=str(ROOT))
    if res.returncode != 0:
        sys.exit(res.returncode)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["infer", "train"], required=True, help="infer = готовые чекпоинты, train = обучение с нуля + инференс")
    ap.add_argument("--seeds", type=int, nargs="+", default=[42, 102, 202], help="сиды для режима train")
    ap.add_argument("--ckpt-dirs", nargs="+", default=[], help="папки чекпоинтов (с joint_model.pt) для режима infer")
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--split", default="test", choices=["val", "test"])
    ap.add_argument("--thr", type=float, default=0.0)
    ap.add_argument("--out-dir", default="runs/pipeline_out")
    ap.add_argument("--submission", default="answer.csv")
    a = ap.parse_args()

    py = sys.executable
    out_root = ROOT / a.out_dir
    out_root.mkdir(parents=True, exist_ok=True)

    ckpt_dirs = []
    if a.mode == "train":
        for seed in a.seeds:
            run_dir = out_root / f"joint_numhint_full_s{seed}"
            run_cmd([
                py, ROOT / "scripts" / "train_joint_span.py",
                "--train-full",
                "--epochs", str(a.epochs),
                "--num-hint",
                "--bce-smooth", "0.02",
                "--seed", str(seed),
                "--out-dir", str(run_dir),
            ])
            ckpt_dirs.append(run_dir / "best")
    else:
        if not a.ckpt_dirs:
            default_ckpts = [
                ROOT / "runs" / f"joint_numhint_full_s{s}" / "best"
                for s in (42, 102, 202)
            ]
            ckpt_dirs = default_ckpts
        else:
            ckpt_dirs = [Path(p) if Path(p).is_absolute() else (ROOT / p) for p in a.ckpt_dirs]

    for cdir in ckpt_dirs:
        if not (cdir / "joint_model.pt").exists():
            print(f"Ошибка: не найден чекпоинт {cdir / 'joint_model.pt'}", file=sys.stderr)
            sys.exit(1)

    probs_files = []
    for idx, cdir in enumerate(ckpt_dirs):
        pred_csv = out_root / f"{a.split}_seed_{idx}.csv"
        run_cmd([
            py, ROOT / "scripts" / "train_joint_span.py",
            "--eval-only",
            "--ckpt", str(cdir),
            "--split", a.split,
            "--thr", str(a.thr),
            "--out", str(pred_csv),
        ])
        probs_files.append(pred_csv.with_suffix(".probs.jsonl"))

    ens_csv = out_root / f"{a.split}_ensemble.csv"
    if len(probs_files) == 1:
        final_pred_csv = out_root / f"{a.split}_seed_0.csv"
    else:
        run_cmd([
            py, ROOT / "scripts" / "ensemble_joint.py",
            "--probs", *[str(p) for p in probs_files],
            "--split", a.split,
            "--thr", str(a.thr),
            "--out", str(ens_csv),
        ])
        final_pred_csv = ens_csv

    if a.split == "test":
        run_cmd([
            py, ROOT / "scripts" / "make_submission.py",
            str(final_pred_csv),
            a.submission,
        ])
        print(f"\nГотово: итоговый сабмит сохранён в {ROOT / a.submission}")
    else:
        print(f"\nГотово: предсказания на val сохранены в {final_pred_csv}")


if __name__ == "__main__":
    main()
