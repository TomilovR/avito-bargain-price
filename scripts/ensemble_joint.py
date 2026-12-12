r"""Усреднение вероятностей (ансамбль сидов) поверх .probs.jsonl от scripts/train_joint_span.py.

Использование:
    python scripts/ensemble_joint.py \
        --probs runs/test_joint_numhint_full_s42.probs.jsonl \
                runs/test_joint_numhint_full_s102.probs.jsonl \
                runs/test_joint_numhint_full_s202.probs.jsonl \
        --split test --thr 0.0 --out runs/test_joint_numhint_full_ens3.csv
"""
import argparse
import json
import math
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from metric import error_types, macro_f1

ROOT = Path(__file__).resolve().parent.parent


def load_probs_jsonl(path: Path):
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--probs", nargs="+", required=True, help="список .probs.jsonl файлов")
    ap.add_argument("--split", default="test", choices=["val", "test"])
    ap.add_argument("--thr", type=float, default=0.0, help="единый порог log(P_span / P_NONE)")
    ap.add_argument("--out", required=True, help="выходной CSV с колонкой pred")
    a = ap.parse_args()

    df = pd.read_csv(ROOT / "data" / f"{a.split}.csv", dtype=str, keep_default_na=False)
    models_probs = []
    for p_str in a.probs:
        p = Path(p_str)
        if not p.is_absolute():
            p = ROOT / p
        rows = load_probs_jsonl(p)
        assert len(rows) == len(df), f"Длина {p} ({len(rows)}) != {a.split}.csv ({len(df)})"
        models_probs.append(rows)

    n_models = len(models_probs)
    best_spans = []
    margins = []
    preds = []
    merged_probs = []

    for i, cid in enumerate(df["chat_id"]):
        agg = {}
        for mp in models_probs:
            assert mp[i]["chat_id"] == cid, f"Несовпадение chat_id на строке {i}: {mp[i]['chat_id']} != {cid}"
            for k, v in mp[i]["probs"].items():
                agg[k] = agg.get(k, 0.0) + float(v) / n_models

        null_p = max(agg.get("NONE", 0.0), 1e-12)
        span_items = [(k, v) for k, v in agg.items() if k != "NONE" and "\n" not in k]
        if not span_items:
            best_span = "NONE"
            margin = -1e4
            pred = "NONE"
        else:
            best_span, best_p = max(span_items, key=lambda kv: kv[1])
            best_p = max(best_p, 1e-12)
            margin = math.log(best_p) - math.log(null_p)
            pred = best_span if margin > a.thr else "NONE"

        top5 = sorted(span_items, key=lambda kv: kv[1], reverse=True)[:5]
        pr_out = {"NONE": round(null_p, 5)}
        for k, v in top5:
            pr_out[k] = round(v, 5)

        best_spans.append(best_span)
        margins.append(round(margin, 4))
        preds.append(pred)
        merged_probs.append({"chat_id": cid, "probs": pr_out})

    out_df = df.drop(columns=["payload"]).copy()
    out_df["best_span"] = best_spans
    out_df["margin"] = margins
    out_df["pred"] = preds

    out_path = Path(a.out)
    if not out_path.is_absolute():
        out_path = ROOT / out_path
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(out_path, index=False)

    probs_out = out_path.with_suffix(".probs.jsonl")
    with probs_out.open("w", encoding="utf-8") as f:
        for row in merged_probs:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    print(f"Ensemble ({n_models} models, thr={a.thr:+.2f}) saved: {out_path} (+ {probs_out.name})", flush=True)
    if "target" in out_df.columns:
        macro_f1(out_df)
        print(error_types(out_df).to_string())


if __name__ == "__main__":
    main()
