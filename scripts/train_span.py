"""Базовый QA span-экстрактор на deepvk/RuModernBERT-base (start/end по репликам покупателя, [CLS] = NONE).

Обучение:
    python scripts/train_span.py --epochs 4 --out-dir runs/span_rumodernbert

Инференс на test.csv:
    python scripts/train_span.py --eval-only --ckpt runs/span_rumodernbert/best --split test --out runs/test_span.csv
"""
import argparse
import json
import math
import os
import random
import sys
import time
from pathlib import Path

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from transformers import AutoModelForQuestionAnswering, AutoTokenizer, get_cosine_schedule_with_warmup

sys.path.insert(0, str(Path(__file__).resolve().parent))
from metric import VERTICALS, error_types, f1_counts, macro_f1

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MODEL = "deepvk/RuModernBERT-base"
DEFAULT_REV = "patched-tokenizer"


def seed_everything(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def format_chat(vertical: str, payload: str):
    """Собирает текст чата и точные символьные интервалы реплик покупателя [(s, e, msg_idx), ...]."""
    msgs = json.loads(payload)
    # Сжимаем серии одинаковых подряд идущих '<IMAGE>' от одной стороны
    compact = []
    for m in msgs:
        txt = m["text"]
        if compact and txt.strip() == "<IMAGE>" and compact[-1]["text"].strip() == "<IMAGE>" and compact[-1]["side"] == m["side"]:
            continue
        compact.append(m)

    parts = [f"Категория: {vertical}\n"]
    cur = len(parts[0])
    buyer_spans = []
    for mi, m in enumerate(compact):
        pref = "С: " if m["side"] else "П: "
        txt = m["text"]
        parts.append(pref)
        cur += len(pref)
        s0 = cur
        parts.append(txt)
        cur += len(txt)
        if not m["side"]:
            buyer_spans.append((s0, cur, mi + 1))
        parts.append("\n")
        cur += 1
    return "".join(parts), buyer_spans


def find_target_char_span(full_text: str, buyer_spans: list, target: str):
    """Находит символьные границы target в репликах покупателя (предпочитает границы слов и последнее вхождение)."""
    if not target or target == "NONE":
        return None
    cands = []
    for bs, be, _ in buyer_spans:
        seg = full_text[bs:be]
        st = 0
        while True:
            idx = seg.find(target, st)
            if idx == -1:
                break
            l_ok = (idx == 0) or (not seg[idx - 1].isalnum())
            r_ok = (idx + len(target) == len(seg)) or (not seg[idx + len(target)].isalnum())
            cands.append((bs + idx, bs + idx + len(target), l_ok and r_ok))
            st = idx + 1
    if not cands:
        return None
    good = [c for c in cands if c[2]]
    cs, ce, _ = good[-1] if good else cands[-1]
    return cs, ce


def encode_dataset(df: pd.DataFrame, tokenizer, max_length: int = 1536, is_train: bool = True):
    """Токенизирует датасет с сохранением buyer_mask, msg_ids и offsets (для точного восстановления текста)."""
    items = []
    aligned_pos = 0
    total_pos = 0
    truncated = 0

    for row_idx, r in df.iterrows():
        full_text, buyer_spans = format_chat(r["vertical"], r["payload"])
        enc = tokenizer(
            full_text,
            return_offsets_mapping=True,
            add_special_tokens=True,
            truncation=False,
        )
        input_ids = enc["input_ids"]
        offsets = enc["offset_mapping"]

        # Если чат длиннее max_length: оставляем [CLS] + префикс "Категория: ..." + хвост чата + [SEP]
        if len(input_ids) > max_length:
            truncated += 1
            header_end = full_text.find("\n") + 1
            head_toks = 1
            for ti in range(1, len(offsets)):
                a, b = offsets[ti]
                if b <= header_end:
                    head_toks = ti + 1
                else:
                    break
            keep_tail = max_length - head_toks - 1  # -1 под финальный [SEP]
            input_ids = input_ids[:head_toks] + input_ids[-keep_tail - 1:]
            offsets = offsets[:head_toks] + offsets[-keep_tail - 1:]

        seq_len = len(input_ids)
        buyer_mask = [False] * seq_len
        msg_ids = [0] * seq_len
        buyer_mask[0] = True  # [CLS] всегда разрешён как NONE

        # Маппим каждый токен к реплике покупателя (два указателя, O(seq_len + len(buyer_spans)))
        bi = 0
        n_bs = len(buyer_spans)
        for ti in range(1, seq_len):
            a, b = offsets[ti]
            if a == b:
                continue
            while bi < n_bs and buyer_spans[bi][1] <= a:
                bi += 1
            if bi < n_bs:
                bs, be, mid = buyer_spans[bi]
                # Токен принадлежит реплике П, если его содержательная часть (после ведущего пробела) попадает в [bs, be)
                eff_a = a
                while eff_a < b and full_text[eff_a] in " \t\n\r":
                    eff_a += 1
                if eff_a < b and eff_a >= bs and b <= be:
                    buyer_mask[ti] = True
                    msg_ids[ti] = mid

        start_pos = 0
        end_pos = 0
        target = r["target"] if "target" in df.columns else None
        if target is not None and target != "NONE":
            total_pos += 1
            char_span = find_target_char_span(full_text, buyer_spans, target)
            if char_span is not None:
                cs, ce = char_span
                ts = te = None
                for ti in range(1, seq_len):
                    if not buyer_mask[ti]:
                        continue
                    a, b = offsets[ti]
                    if a == b:
                        continue
                    if b > cs and a < ce:
                        if ts is None:
                            ts = ti
                        te = ti
                if ts is not None and te is not None and msg_ids[ts] == msg_ids[te]:
                    start_pos = ts
                    end_pos = te
                    aligned_pos += 1

        items.append({
            "idx": row_idx,
            "vertical": r["vertical"],
            "input_ids": input_ids,
            "buyer_mask": buyer_mask,
            "msg_ids": msg_ids,
            "start_pos": start_pos,
            "end_pos": end_pos,
            "full_text": None if is_train else full_text,
            "offsets": None if is_train else offsets,
            "target": target,
        })

    if total_pos > 0:
        print(
            f"  encoded {len(items)} chats: pos_aligned={aligned_pos}/{total_pos} "
            f"({100.0 * aligned_pos / total_pos:.2f}%), truncated={truncated}",
            flush=True,
        )
    else:
        print(f"  encoded {len(items)} chats: truncated={truncated}", flush=True)
    return items


def make_length_batches(items, max_tokens=4096, max_batch=16, shuffle=True):
    """Группирует чаты похожей длины в батчи с ограничением по общему числу токенов (быстро и без OOM)."""
    order = sorted(range(len(items)), key=lambda i: len(items[i]["input_ids"]))
    if shuffle:
        # Лёгкий шум вокруг длин, чтобы состав батчей менялся каждую эпоху
        chunk = 64
        for i in range(0, len(order), chunk):
            sub = order[i:i + chunk]
            random.shuffle(sub)
            order[i:i + chunk] = sub

    batches = []
    cur = []
    cur_max = 0
    for idx in order:
        L = len(items[idx]["input_ids"])
        new_max = max(cur_max, L)
        if cur and (len(cur) >= max_batch or new_max * (len(cur) + 1) > max_tokens):
            batches.append(cur)
            cur = [idx]
            cur_max = L
        else:
            cur.append(idx)
            cur_max = new_max
    if cur:
        batches.append(cur)

    if shuffle:
        random.shuffle(batches)
    return batches


def collate_batch(items, indices, pad_id: int, device):
    max_len = max(len(items[i]["input_ids"]) for i in indices)
    bsz = len(indices)
    input_ids = torch.full((bsz, max_len), pad_id, dtype=torch.long)
    attention_mask = torch.zeros((bsz, max_len), dtype=torch.long)
    buyer_mask = torch.zeros((bsz, max_len), dtype=torch.bool)
    start_pos = torch.zeros(bsz, dtype=torch.long)
    end_pos = torch.zeros(bsz, dtype=torch.long)
    verticals = []

    for b, idx in enumerate(indices):
        it = items[idx]
        L = len(it["input_ids"])
        input_ids[b, :L] = torch.tensor(it["input_ids"], dtype=torch.long)
        attention_mask[b, :L] = 1
        buyer_mask[b, :L] = torch.tensor(it["buyer_mask"], dtype=torch.bool)
        start_pos[b] = it["start_pos"]
        end_pos[b] = it["end_pos"]
        verticals.append(it["vertical"])

    return (
        input_ids.to(device, non_blocking=True),
        attention_mask.to(device, non_blocking=True),
        buyer_mask.to(device, non_blocking=True),
        start_pos.to(device, non_blocking=True),
        end_pos.to(device, non_blocking=True),
        verticals,
    )


def masked_ce_loss(logits: torch.Tensor, target: torch.Tensor, valid_mask: torch.Tensor, label_smoothing: float = 0.0):
    """Численно стабильный cross-entropy (fp32) с label smoothing строго по валидным позициям (CLS + П)."""
    masked = logits.float().masked_fill(~valid_mask, float("-inf"))
    log_p = F.log_softmax(masked, dim=-1)
    nll = -log_p.gather(1, target.unsqueeze(1)).squeeze(1)
    if label_smoothing > 0.0:
        smooth_lp = log_p.masked_fill(~valid_mask, 0.0)
        denom = valid_mask.sum(dim=-1).clamp(min=1).to(log_p.dtype)
        smooth_loss = -smooth_lp.sum(dim=-1) / denom
        return (1.0 - label_smoothing) * nll + label_smoothing * smooth_loss
    return nll


def clean_span_text(s: str) -> str:
    """Минимальная чистка границ токена (убирает ведущие/хвостовые пробелы и прилипшую запятую после точки)."""
    s = s.strip()
    if s.endswith(".,"):
        s = s[:-1]
    if s.endswith("?"):
        s = s[:-1].rstrip()
    return s if s else "NONE"


@torch.no_grad()
def predict_items(model, items, pad_id: int, device, max_span_tokens: int = 12, max_tokens: int = 8192, max_batch: int = 32):
    """Прогоняет модель по items и возвращает лучший спан, margin и top-5 вероятностей."""
    model.eval()
    batches = make_length_batches(items, max_tokens=max_tokens, max_batch=max_batch, shuffle=False)
    results = [None] * len(items)

    for indices in batches:
        input_ids, attention_mask, buyer_mask, _, _, _ = collate_batch(items, indices, pad_id, device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            out = model(input_ids=input_ids, attention_mask=attention_mask)
        s_logits = out.start_logits.float().masked_fill(~buyer_mask, float("-inf")).cpu().numpy()
        e_logits = out.end_logits.float().masked_fill(~buyer_mask, float("-inf")).cpu().numpy()

        for b, idx in enumerate(indices):
            it = items[idx]
            L = len(it["input_ids"])
            sl = s_logits[b, :L]
            el = e_logits[b, :L]
            # log-softmax по валидным позициям для калиброванных вероятностей ансамбля
            sl_max = np.max(sl)
            el_max = np.max(el)
            lps = sl - sl_max - np.log(np.sum(np.exp(sl - sl_max)))
            lpe = el - el_max - np.log(np.sum(np.exp(el - el_max)))

            null_score = float(sl[0] + el[0])
            null_lp = float(lps[0] + lpe[0])
            bmask = it["buyer_mask"]
            mids = it["msg_ids"]
            offs = it["offsets"]
            ft = it["full_text"]

            best_score = -1e9
            best_pair = None
            span_lps = {}  # cleaned_span -> max log-prob
            buyer_pos = [t for t in range(1, L) if bmask[t]]
            for p_i, i in enumerate(buyer_pos):
                si = sl[i]
                lpi = lps[i]
                mi = mids[i]
                for j in buyer_pos[p_i:]:
                    if j - i >= max_span_tokens or mids[j] != mi:
                        break
                    sc = float(si + el[j])
                    if sc > best_score:
                        best_score = sc
                        best_pair = (i, j)
                    lp = float(lpi + lpe[j])
                    if lp > -12.0:  # отсекаем совсем нулевые хвосты для скорости
                        txt = clean_span_text(ft[offs[i][0]:offs[j][1]])
                        if txt != "NONE":
                            prev = span_lps.get(txt)
                            if prev is None or lp > prev:
                                span_lps[txt] = lp

            if best_pair is None:
                best_span = "NONE"
                margin = -1e4
            else:
                i, j = best_pair
                best_span = clean_span_text(ft[offs[i][0]:offs[j][1]])
                margin = best_score - null_score
                if best_span == "NONE":
                    margin = -1e4
                else:
                    lp_best = float(lps[i] + lpe[j])
                    if best_span not in span_lps or lp_best > span_lps[best_span]:
                        span_lps[best_span] = lp_best

            # Топ-5 спанов + NONE, нормированные в распределение вероятностей для ансамбля
            top_items = sorted(span_lps.items(), key=lambda kv: kv[1], reverse=True)[:5]
            cand_map = {"NONE": null_lp}
            for k_txt, v_lp in top_items:
                cand_map[k_txt] = v_lp
            m_lp = max(cand_map.values())
            exps = {k: math.exp(v - m_lp) for k, v in cand_map.items()}
            z = sum(exps.values())
            probs = {k: round(v / z, 5) for k, v in exps.items()}

            results[idx] = {
                "best_span": best_span,
                "margin": round(margin, 4),
                "null_score": round(null_score, 4),
                "span_score": round(best_score, 4),
                "probs": probs,
            }
    return results


def apply_thresholds(df_base: pd.DataFrame, results: list, thresholds: dict) -> pd.DataFrame:
    out = df_base.copy()
    out["best_span"] = [r["best_span"] for r in results]
    out["margin"] = [r["margin"] for r in results]
    preds = []
    for v, r in zip(out["vertical"], results):
        thr = thresholds.get(v, 0.0)
        preds.append(r["best_span"] if r["margin"] > thr else "NONE")
    out["pred"] = preds
    return out


def tune_thresholds_cv(df_eval: pd.DataFrame, n_splits: int = 5):
    """Подбирает порог margin отдельно по вертикалям и проверяет его честность через K-fold CV на val."""
    grid = np.linspace(-4.0, 4.0, 81)
    best_thrs = {}
    for v in VERTICALS:
        d = df_eval[df_eval.vertical == v]
        best_f1, best_t = -1.0, 0.0
        g = d["target"].tolist()
        spans = d["best_span"].tolist()
        margins = d["margin"].to_numpy()
        for t in grid:
            preds = [s if m > t else "NONE" for s, m in zip(spans, margins)]
            _, _, _, f1 = f1_counts(g, preds)
            if f1 > best_f1:
                best_f1, best_t = f1, float(t)
        best_thrs[v] = round(best_t, 2)

    # OOF проверка, чтобы видеть, не переобучились ли пороги на val
    oof_preds = [""] * len(df_eval)
    rng = np.random.RandomState(42)
    for v in VERTICALS:
        idxs = df_eval.index[df_eval.vertical == v].to_numpy().copy()
        rng.shuffle(idxs)
        folds = np.array_split(idxs, n_splits)
        for fi in range(n_splits):
            val_idx = folds[fi]
            tr_idx = np.concatenate([folds[k] for k in range(n_splits) if k != fi])
            d_tr = df_eval.loc[tr_idx]
            g_tr = d_tr["target"].tolist()
            s_tr = d_tr["best_span"].tolist()
            m_tr = d_tr["margin"].to_numpy()
            best_f1, best_t = -1.0, 0.0
            for t in grid:
                pr = [s if m > t else "NONE" for s, m in zip(s_tr, m_tr)]
                _, _, _, f1 = f1_counts(g_tr, pr)
                if f1 > best_f1:
                    best_f1, best_t = f1, float(t)
            for idx in val_idx:
                oof_preds[idx] = df_eval.at[idx, "best_span"] if df_eval.at[idx, "margin"] > best_t else "NONE"

    d_oof = df_eval.copy()
    d_oof["pred"] = oof_preds
    oof_score, _ = macro_f1(d_oof, verbose=False)
    return best_thrs, oof_score


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--revision", default=DEFAULT_REV)
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--max-length", type=int, default=1536)
    ap.add_argument("--max-tokens", type=int, default=4096, help="лимит токенов на один микробатч")
    ap.add_argument("--max-batch", type=int, default=16)
    ap.add_argument("--target-batch", type=int, default=16, help="эффективный размер батча (grad accum)")
    ap.add_argument("--services-weight", type=float, default=1.0, help="вес loss для вертикали Services")
    ap.add_argument("--label-smoothing", type=float, default=0.0, help="masked label smoothing (напр. 0.05)")
    ap.add_argument("--eval-half-epoch", action="store_true", help="проверять val также в середине каждой эпохи")
    ap.add_argument("--grad-ckpt", action="store_true", help="включить gradient checkpointing для экономии VRAM")
    ap.add_argument("--limit-train", type=int, default=0, help="0 = весь train.csv (иначе срез для smoke-теста)")
    ap.add_argument("--limit-val", type=int, default=0, help="0 = весь val.csv")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out-dir", default="runs/span_rumodernbert")
    ap.add_argument("--eval-only", action="store_true")
    ap.add_argument("--ckpt", default="")
    ap.add_argument("--split", default="val")
    ap.add_argument("--thresholds-json", default="")
    ap.add_argument("--out", default="")
    a = ap.parse_args()

    seed_everything(a.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device} ({torch.cuda.get_device_name(0) if device.type == 'cuda' else 'CPU'})", flush=True)

    if a.eval_only:
        ckpt_dir = Path(a.ckpt)
        if not ckpt_dir.is_absolute():
            ckpt_dir = ROOT / ckpt_dir
        tok = AutoTokenizer.from_pretrained(ckpt_dir)
        model = AutoModelForQuestionAnswering.from_pretrained(ckpt_dir).to(device)
        df = pd.read_csv(ROOT / "data" / f"{a.split}.csv", dtype=str, keep_default_na=False)
        items = encode_dataset(df, tok, max_length=a.max_length, is_train=False)
        t0 = time.time()
        res = predict_items(model, items, tok.pad_token_id, device)
        dt = time.time() - t0
        print(f"Inference {a.split} ({len(df)} chats): {dt:.1f}s ({len(df)/dt:.1f} chats/s)", flush=True)

        thrs = {v: 0.0 for v in VERTICALS}
        if a.thresholds_json:
            thrs = json.loads(Path(a.thresholds_json).read_text(encoding="utf-8"))
        out_df = apply_thresholds(df.drop(columns=["payload"]), res, thrs)
        if a.out:
            out_path = ROOT / a.out
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_df.to_csv(out_path, index=False)
            probs_path = out_path.with_suffix(".probs.jsonl")
            with probs_path.open("w", encoding="utf-8") as f:
                for cid, r in zip(out_df["chat_id"], res):
                    f.write(json.dumps({"chat_id": cid, "probs": r["probs"]}, ensure_ascii=False) + "\n")
            print(f"Saved: {out_path} (+ {probs_path.name})", flush=True)
        if "target" in out_df.columns:
            macro_f1(out_df)
            print(error_types(out_df).to_string())
        return

    out_dir = ROOT / a.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    rev = a.revision if a.revision else None
    print(f"Loading {a.model} (revision={rev})...", flush=True)
    tok = AutoTokenizer.from_pretrained(a.model, revision=rev)
    model = AutoModelForQuestionAnswering.from_pretrained(a.model, revision=rev).to(device)
    if a.grad_ckpt:
        model.gradient_checkpointing_enable()
        print("Gradient checkpointing enabled", flush=True)

    df_tr = pd.read_csv(ROOT / "data" / "train.csv", dtype=str, keep_default_na=False)
    df_va = pd.read_csv(ROOT / "data" / "val.csv", dtype=str, keep_default_na=False)
    if a.limit_train:
        df_tr = df_tr.sample(min(len(df_tr), a.limit_train), random_state=a.seed).reset_index(drop=True)
    if a.limit_val:
        df_va = df_va.sample(min(len(df_va), a.limit_val), random_state=a.seed).reset_index(drop=True)

    print("Encoding train...", flush=True)
    tr_items = encode_dataset(df_tr, tok, max_length=a.max_length, is_train=True)
    print("Encoding val...", flush=True)
    va_items = encode_dataset(df_va, tok, max_length=a.max_length, is_train=False)

    # Оценим число шагов оптимизатора для scheduler
    est_batches = make_length_batches(tr_items, max_tokens=a.max_tokens, max_batch=a.max_batch, shuffle=False)
    est_steps_per_epoch = max(1, math.ceil(len(tr_items) / a.target_batch))
    total_steps = est_steps_per_epoch * a.epochs
    warmup_steps = int(total_steps * 0.1)
    print(f"Batches/epoch ~{len(est_batches)}, opt_steps ~{est_steps_per_epoch}/ep, total ~{total_steps}", flush=True)

    no_decay = ("bias", "LayerNorm.weight", "norm.weight")
    params = [
        {"params": [p for n, p in model.named_parameters() if not any(nd in n for nd in no_decay)], "weight_decay": a.weight_decay},
        {"params": [p for n, p in model.named_parameters() if any(nd in n for nd in no_decay)], "weight_decay": 0.0},
    ]
    optimizer = torch.optim.AdamW(params, lr=a.lr)
    scheduler = get_cosine_schedule_with_warmup(optimizer, warmup_steps, total_steps)

    best_f1 = -1.0
    best_res = None
    zero_thrs = {v: 0.0 for v in VERTICALS}

    def run_val(tag: str):
        nonlocal best_f1, best_res
        t_val = time.time()
        res = predict_items(model, va_items, tok.pad_token_id, device)
        val_df = apply_thresholds(df_va.drop(columns=["payload"]), res, zero_thrs)
        print(f"\n--- Val [{tag}] ---", flush=True)
        score, _ = macro_f1(val_df, verbose=True)
        print(error_types(val_df).to_string(), flush=True)
        print(f"  val eval: {time.time() - t_val:.1f}s ({len(df_va)/(time.time()-t_val):.1f} chats/s)", flush=True)
        if score > best_f1:
            best_f1 = score
            best_res = res
            best_dir = out_dir / "best"
            best_dir.mkdir(parents=True, exist_ok=True)
            model.save_pretrained(best_dir)
            tok.save_pretrained(best_dir)
            val_df.to_csv(out_dir / "val_pred_zero.csv", index=False)
            with (out_dir / "val_probs.jsonl").open("w", encoding="utf-8") as f:
                for cid, r in zip(val_df["chat_id"], res):
                    f.write(json.dumps({"chat_id": cid, "probs": r["probs"]}, ensure_ascii=False) + "\n")
            print(f"  >>> NEW BEST macro-F1 (thr=0): {best_f1:.4f} (saved to {best_dir})", flush=True)
        model.train()

    for ep in range(1, a.epochs + 1):
        model.train()
        batches = make_length_batches(tr_items, max_tokens=a.max_tokens, max_batch=a.max_batch, shuffle=True)
        mid_batch = len(batches) // 2
        t0 = time.time()
        running_loss = 0.0
        seen_samples = 0
        acc_samples = 0
        optimizer.zero_grad(set_to_none=True)

        for bi, indices in enumerate(batches, 1):
            input_ids, attention_mask, buyer_mask, start_pos, end_pos, verticals = collate_batch(
                tr_items, indices, tok.pad_token_id, device
            )
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                out = model(input_ids=input_ids, attention_mask=attention_mask)
                loss_s = masked_ce_loss(out.start_logits, start_pos, buyer_mask, a.label_smoothing)
                loss_e = masked_ce_loss(out.end_logits, end_pos, buyer_mask, a.label_smoothing)
                loss_per = 0.5 * (loss_s + loss_e)
                if a.services_weight != 1.0:
                    w = torch.tensor(
                        [a.services_weight if v == "Services" else 1.0 for v in verticals],
                        device=device,
                        dtype=loss_per.dtype,
                    )
                    loss_per = loss_per * w
                loss = loss_per.sum() / a.target_batch

            loss.backward()
            running_loss += float(loss_per.sum().item())
            bsz = len(indices)
            seen_samples += bsz
            acc_samples += bsz

            if acc_samples >= a.target_batch or bi == len(batches):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                acc_samples = 0

            if bi % 250 == 0 or bi == len(batches):
                print(
                    f"  ep {ep}/{a.epochs} batch {bi}/{len(batches)} "
                    f"loss={running_loss / seen_samples:.4f} lr={scheduler.get_last_lr()[0]:.2e} "
                    f"({time.time() - t0:.0f}s)",
                    flush=True,
                )

            if a.eval_half_epoch and bi == mid_batch and len(batches) >= 20:
                run_val(f"ep {ep - 0.5:.1f}")

        run_val(f"ep {ep}")

    # После обучения проверяем подбор порогов на лучшем чекпоинте (с OOF-валидацией)
    if best_res is not None:
        val_best = apply_thresholds(df_va.drop(columns=["payload"]), best_res, zero_thrs)
        thrs, oof_f1 = tune_thresholds_cv(val_best)
        val_tuned = apply_thresholds(df_va.drop(columns=["payload"]), best_res, thrs)
        tuned_f1, _ = macro_f1(val_tuned, verbose=False)
        print("\n=== Итог лучшего чекпоинта ===", flush=True)
        print(f"macro-F1 (thr=0.0):       {best_f1:.4f}", flush=True)
        print(f"macro-F1 (5-fold CV thr): {oof_f1:.4f}", flush=True)
        print(f"macro-F1 (tuned thr):     {tuned_f1:.4f}  thrs={thrs}", flush=True)
        (out_dir / "thresholds.json").write_text(json.dumps(thrs, indent=2), encoding="utf-8")
        val_tuned.to_csv(out_dir / "val_pred_tuned.csv", index=False)


if __name__ == "__main__":
    main()
