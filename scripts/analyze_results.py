"""Расчёт бутстрэп 95% CI по val.csv, парные сравнения и матрица ошибок 31B vs 150M.

Запуск:
    python scripts/analyze_results.py

В results/ сохраняются только агрегированные метрики и счётчики ошибок без текстов чатов.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from metric import VERTICALS, macro_f1

ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = ROOT / "results"


def _compute_f1_arrays(df: pd.DataFrame):
    """Возвращает бинарные массивы (is_p, is_t, is_c) по индексам вертикалей для быстрого бутстрэпа."""
    y_true = df["target"].to_numpy()
    y_pred = df["pred"].to_numpy()
    verts = df["vertical"].to_numpy()
    is_p = (y_pred != "NONE").astype(np.int32)
    is_t = (y_true != "NONE").astype(np.int32)
    is_c = ((y_pred != "NONE") & (y_pred == y_true)).astype(np.int32)
    by_v = {}
    for v in VERTICALS:
        m = verts == v
        by_v[v] = (is_p[m], is_t[m], is_c[m])
    return by_v


def bootstrap_macro_f1(df: pd.DataFrame, n_boot: int = 2000, seed: int = 42):
    """Стратифицированный по вертикалям бутстрэп macro-F1."""
    rng = np.random.default_rng(seed)
    by_v = _compute_f1_arrays(df)

    point_v = {}
    boot_v = {}
    for v in VERTICALS:
        p, t, c = by_v[v]
        n = len(p)
        denom = p.sum() + t.sum()
        point_v[v] = float(2.0 * c.sum() / denom) if denom else 0.0

        idx = rng.integers(0, n, size=(n_boot, n))
        ps = p[idx].sum(axis=1)
        ts = t[idx].sum(axis=1)
        cs = c[idx].sum(axis=1)
        d = ps + ts
        boot_v[v] = np.where(d > 0, 2.0 * cs / d, 0.0)

    boot_macro = sum(boot_v[v] for v in VERTICALS) / len(VERTICALS)
    point_macro = float(sum(point_v.values()) / len(VERTICALS))
    return {
        "macro_f1": round(point_macro, 4),
        "std": round(float(boot_macro.std(ddof=1)), 4),
        "ci95": [round(float(np.quantile(boot_macro, 0.025)), 4), round(float(np.quantile(boot_macro, 0.975)), 4)],
        "verticals": {v: round(point_v[v], 4) for v in VERTICALS},
        "verticals_std": {v: round(float(boot_v[v].std(ddof=1)), 4) for v in VERTICALS},
    }


def paired_bootstrap_diff(df_a: pd.DataFrame, df_b: pd.DataFrame, n_boot: int = 2000, seed: int = 42):
    """Парный бутстрэп разницы macro-F1(A) - macro-F1(B) на общих выборках."""
    assert (df_a["chat_id"].to_numpy() == df_b["chat_id"].to_numpy()).all()
    rng = np.random.default_rng(seed)
    a_v = _compute_f1_arrays(df_a)
    b_v = _compute_f1_arrays(df_b)

    diffs_v = {}
    point_diff = 0.0
    for v in VERTICALS:
        pa, ta, ca = a_v[v]
        pb, tb, cb = b_v[v]
        n = len(pa)
        fa = 2.0 * ca.sum() / (pa.sum() + ta.sum())
        fb = 2.0 * cb.sum() / (pb.sum() + tb.sum())
        point_diff += (fa - fb) / len(VERTICALS)

        idx = rng.integers(0, n, size=(n_boot, n))
        da = pa[idx].sum(axis=1) + ta[idx].sum(axis=1)
        db = pb[idx].sum(axis=1) + tb[idx].sum(axis=1)
        bfa = np.where(da > 0, 2.0 * ca[idx].sum(axis=1) / da, 0.0)
        bfb = np.where(db > 0, 2.0 * cb[idx].sum(axis=1) / db, 0.0)
        diffs_v[v] = bfa - bfb

    boot_diff = sum(diffs_v[v] for v in VERTICALS) / len(VERTICALS)
    return {
        "diff": round(float(point_diff), 4),
        "std": round(float(boot_diff.std(ddof=1)), 4),
        "ci95": [round(float(np.quantile(boot_diff, 0.025)), 4), round(float(np.quantile(boot_diff, 0.975)), 4)],
        "p_a_gt_b": round(float((boot_diff > 0).mean()), 3),
    }


def classify_errors(df: pd.DataFrame):
    c = {"ok": 0, "extra": 0, "miss": 0, "diff_num": 0, "boundary": 0}
    for g, p in zip(df["target"], df["pred"]):
        if g == p:
            c["ok"] += 1
        elif g == "NONE":
            c["extra"] += 1
        elif p == "NONE":
            c["miss"] += 1
        elif g in p or p in g:
            c["boundary"] += 1
        else:
            c["diff_num"] += 1
    c["total_errors"] = len(df) - c["ok"]
    return c


def compare_31b_vs_encoder(df_31b: pd.DataFrame, df_enc: pd.DataFrame):
    """Сравнение ошибок 31B LLM и 150M энкодера на val.csv (непересекающиеся ошибки, oracle, типы)."""
    assert (df_31b["chat_id"].to_numpy() == df_enc["chat_id"].to_numpy()).all()
    both_ok = 0
    only_31b_ok = 0
    only_enc_ok = 0
    both_wrong = 0
    oracle_preds = []

    only_31b_enc_err_types = {"extra": 0, "miss": 0, "diff_num": 0, "boundary": 0}
    only_enc_31b_err_types = {"extra": 0, "miss": 0, "diff_num": 0, "boundary": 0}

    for g, p31, pe in zip(df_31b["target"], df_31b["pred"], df_enc["pred"]):
        ok31 = p31 == g
        oke = pe == g
        if ok31 and oke:
            both_ok += 1
            oracle_preds.append(g)
        elif ok31 and not oke:
            only_31b_ok += 1
            oracle_preds.append(g)
            k = "extra" if g == "NONE" else ("miss" if pe == "NONE" else ("boundary" if (g in pe or pe in g) else "diff_num"))
            only_31b_enc_err_types[k] += 1
        elif oke and not ok31:
            only_enc_ok += 1
            oracle_preds.append(g)
            k = "extra" if g == "NONE" else ("miss" if p31 == "NONE" else ("boundary" if (g in p31 or p31 in g) else "diff_num"))
            only_enc_31b_err_types[k] += 1
        else:
            both_wrong += 1
            oracle_preds.append(pe)

    d_or = df_enc.copy()
    d_or["pred"] = oracle_preds
    or_sc, _ = macro_f1(d_or, verbose=False)

    return {
        "both_ok": both_ok,
        "only_31b_ok": only_31b_ok,
        "only_enc_ok": only_enc_ok,
        "both_wrong": both_wrong,
        "oracle_macro_f1": round(float(or_sc), 4),
        "where_31b_wins_enc_error_type": only_31b_enc_err_types,
        "where_enc_wins_31b_error_type": only_enc_31b_err_types,
    }


def load_pred_csv(rel_path: str, val_base: pd.DataFrame):
    p = ROOT / rel_path
    if not p.exists():
        return None
    df = pd.read_csv(p, dtype=str, keep_default_na=False)
    if "target" not in df.columns or "vertical" not in df.columns:
        df = val_base[["chat_id", "vertical", "target"]].merge(df[["chat_id", "pred"]], on="chat_id")
    # гарантируем единый порядок chat_id как в val.csv
    df = val_base[["chat_id"]].merge(df[["chat_id", "vertical", "target", "pred"]], on="chat_id")
    return df


def main():
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    val_base = pd.read_csv(ROOT / "data" / "val.csv", dtype=str, keep_default_na=False)

    candidates = [
        ("gemma4_31b_api", "runs/val_full_g31_min.csv"),
        ("qwen35_4b_ollama", "runs/val_full_qwen35_4b.csv"),
        ("qa_rumodernbert_v1", "runs/span_rumodernbert_v1/val_pred_zero.csv"),
        ("qa_rumodernbert_v2_thr0", "runs/span_rumodernbert_v2/val_pred_zero.csv"),
        ("joint_v1_thr0", "runs/joint_rumodernbert_v1/val_pred_zero.csv"),
        ("joint_numhint_v1_thr0", "runs/joint_rumodernbert_numhint_v1/val_pred_zero.csv"),
        ("joint_numhint_v2_s42", "runs/joint_rumodernbert_numhint_v2/val_pred_zero.csv"),
        ("joint_numhint_v2_s102", "runs/joint_rumodernbert_numhint_v2_s102/val_pred_zero.csv"),
        ("joint_numhint_v2_s202", "runs/joint_rumodernbert_numhint_v2_s202/val_pred_zero.csv"),
        ("joint_numhint_v2_ens3_val", "runs/val_joint_numhint_v2_ens3.csv"),
        ("joint_nohint_s42", "runs/joint_rumodernbert_nohint_s42/val_pred_zero.csv"),
        ("joint_rdrop_v1", "runs/joint_rumodernbert_rdrop_v1/val_pred_zero.csv"),
    ]

    summary = {"val_size": len(val_base), "val_pos_by_vertical": {}, "models": {}, "comparisons": {}}
    for v in VERTICALS:
        sub = val_base[val_base["vertical"] == v]
        summary["val_pos_by_vertical"][v] = {
            "total": int(len(sub)),
            "with_price": int((sub["target"] != "NONE").sum()),
        }

    loaded = {}
    for name, rel in candidates:
        df = load_pred_csv(rel, val_base)
        if df is None:
            continue
        loaded[name] = df
        bs = bootstrap_macro_f1(df)
        err = classify_errors(df)
        summary["models"][name] = {**bs, "errors": err}
        print(
            f"{name:26s} | macro-F1={bs['macro_f1']:.4f} +/- {bs['std']:.4f} "
            f"CI95={bs['ci95']} | ok={err['ok']} ex={err['extra']} mi={err['miss']} dn={err['diff_num']} bd={err['boundary']}"
        )

    # Парные сравнения и разбор ошибок 31B vs лучший локальный на val
    best_local_key = "joint_numhint_v2_ens3_val" if "joint_numhint_v2_ens3_val" in loaded else "joint_numhint_v2_s42"
    if "gemma4_31b_api" in loaded and best_local_key in loaded:
        summary["comparisons"][f"{best_local_key}_vs_31b"] = {
            "paired_bootstrap": paired_bootstrap_diff(loaded[best_local_key], loaded["gemma4_31b_api"]),
            "error_overlap": compare_31b_vs_encoder(loaded["gemma4_31b_api"], loaded[best_local_key]),
        }
    if "joint_numhint_v2_s42" in loaded and "joint_nohint_s42" in loaded:
        summary["comparisons"]["numhint_vs_nohint_s42"] = paired_bootstrap_diff(
            loaded["joint_numhint_v2_s42"], loaded["joint_nohint_s42"]
        )
    if "joint_numhint_v2_ens3_val" in loaded and "joint_numhint_v2_s42" in loaded:
        seed_scores = [
            summary["models"][k]["macro_f1"]
            for k in ("joint_numhint_v2_s42", "joint_numhint_v2_s102", "joint_numhint_v2_s202")
            if k in summary["models"]
        ]
        summary["comparisons"]["val_3seeds_summary"] = {
            "individual_macro_f1": seed_scores,
            "mean": round(float(np.mean(seed_scores)), 4),
            "std": round(float(np.std(seed_scores, ddof=1)), 4) if len(seed_scores) > 1 else 0.0,
            "ensemble_macro_f1": summary["models"]["joint_numhint_v2_ens3_val"]["macro_f1"],
            "paired_ens_vs_s42": paired_bootstrap_diff(loaded["joint_numhint_v2_ens3_val"], loaded["joint_numhint_v2_s42"]),
        }

    out_json = RESULTS_DIR / "val_metrics_bootstrap.json"
    out_json.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved: {out_json}")


if __name__ == "__main__":
    main()
