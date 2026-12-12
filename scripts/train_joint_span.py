"""Обучение и инференс Joint Span-экстрактора на базе deepvk/RuModernBERT-base.

Билинейная голова по окну до 12 токенов + общий softmax с NONE, Multi-Occurrence Marginal Loss,
EMA весов, взвешивание вертикалей под macro-F1 и опциональный --num-hint в шапке чата.

Обучение на train с валидацией:
    python scripts/train_joint_span.py --epochs 4 --eval-half-epoch --bce-smooth 0.02 --best-ema-only --num-hint --out-dir runs/joint_rumodernbert_numhint_v2

Инференс на test.csv:
    python scripts/train_joint_span.py --eval-only --ckpt runs/joint_rumodernbert_numhint_v2/best --split test --out runs/test_joint.csv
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
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoConfig, AutoModel, AutoTokenizer, get_cosine_schedule_with_warmup

sys.path.insert(0, str(Path(__file__).resolve().parent))
from metric import VERTICALS, error_types, macro_f1
from num_hint import build_num_hint
from train_span import clean_span_text, format_chat, make_length_batches

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MODEL = "deepvk/RuModernBERT-base"
DEFAULT_REV = "patched-tokenizer"


def seed_everything(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def find_all_target_char_spans(full_text: str, buyer_spans: list, target: str):
    """Возвращает все символьные интервалы target в репликах покупателя (приоритет границам слов)."""
    if not target or target == "NONE":
        return []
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
        return []
    good = [(s, e) for s, e, ok in cands if ok]
    return good if good else [(s, e) for s, e, _ in cands]


def format_chat_joint(vertical: str, payload: str, use_num_hint: bool = False):
    """Форматирует чат и при use_num_hint добавляет строку порядка чисел покупателя в шапку (вне buyer_spans)."""
    full_text, buyer_spans = format_chat(vertical, payload)
    cat_end = full_text.find("\n") + 1
    if not use_num_hint:
        return full_text, buyer_spans, cat_end
    hint = build_num_hint(payload)
    if not hint:
        return full_text, buyer_spans, cat_end
    ins = hint + "\n"
    delta = len(ins)
    full_text = full_text[:cat_end] + ins + full_text[cat_end:]
    buyer_spans = [(bs + delta, be + delta, mid) for bs, be, mid in buyer_spans]
    return full_text, buyer_spans, cat_end + delta


def encode_dataset_multi(
    df: pd.DataFrame,
    tokenizer,
    max_length: int = 1536,
    max_span_tokens: int = 12,
    is_train: bool = True,
    use_num_hint: bool = False,
):
    """Токенизирует датасет, сохраняя ВСЕ точные токенные вхождения target для Multi-Occurrence Loss."""
    items = []
    aligned_pos = 0
    total_pos = 0
    multi_pos = 0
    truncated = 0

    for row_idx, r in df.iterrows():
        full_text, buyer_spans, header_end = format_chat_joint(r["vertical"], r["payload"], use_num_hint=use_num_hint)
        enc = tokenizer(
            full_text,
            return_offsets_mapping=True,
            add_special_tokens=True,
            truncation=False,
        )
        input_ids = enc["input_ids"]
        offsets = enc["offset_mapping"]

        if len(input_ids) > max_length:
            truncated += 1
            head_toks = 1
            for ti in range(1, len(offsets)):
                a, b = offsets[ti]
                if b <= header_end:
                    head_toks = ti + 1
                else:
                    break
            keep_tail = max_length - head_toks - 1
            input_ids = input_ids[:head_toks] + input_ids[-keep_tail - 1:]
            offsets = offsets[:head_toks] + offsets[-keep_tail - 1:]

        seq_len = len(input_ids)
        msg_ids = [0] * seq_len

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
                eff_a = a
                while eff_a < b and full_text[eff_a] in " \t\n\r":
                    eff_a += 1
                if eff_a < b and eff_a >= bs and b <= be:
                    msg_ids[ti] = mid

        gold_spans = []
        target = r["target"] if "target" in df.columns else None
        if target is not None and target != "NONE":
            total_pos += 1
            char_spans = find_all_target_char_spans(full_text, buyer_spans, target)
            seen = set()
            for cs, ce in char_spans:
                ts = te = None
                for ti in range(1, seq_len):
                    if msg_ids[ti] == 0:
                        continue
                    a, b = offsets[ti]
                    if a == b:
                        continue
                    if b > cs and a < ce:
                        if ts is None:
                            ts = ti
                        te = ti
                if ts is not None and te is not None and msg_ids[ts] == msg_ids[te] and (te - ts) < max_span_tokens:
                    pair = (ts, te)
                    if pair not in seen:
                        seen.add(pair)
                        gold_spans.append(pair)
            if gold_spans:
                aligned_pos += 1
                if len(gold_spans) >= 2:
                    multi_pos += 1

        items.append({
            "idx": row_idx,
            "vertical": r["vertical"],
            "input_ids": input_ids,
            "msg_ids": msg_ids,
            "gold_spans": gold_spans,  # [] означает NONE
            "full_text": None if is_train else full_text,
            "offsets": None if is_train else offsets,
            "target": target,
        })

    if total_pos > 0:
        print(
            f"  encoded {len(items)} chats: pos_aligned={aligned_pos}/{total_pos} "
            f"({100.0 * aligned_pos / total_pos:.2f}%), multi_occ={multi_pos}, truncated={truncated}",
            flush=True,
        )
    else:
        print(f"  encoded {len(items)} chats: truncated={truncated}", flush=True)
    return items


class JointSpanModel(nn.Module):
    """Энкодер + Joint Span Scorer (билинейное окно ширины W) + Multi-Sample Dropout."""

    def __init__(self, encoder: nn.Module, hidden_size: int, proj_dim: int = 256, max_span_tokens: int = 12):
        super().__init__()
        self.encoder = encoder
        self.hidden_size = hidden_size
        self.proj_dim = proj_dim
        self.max_span_tokens = max_span_tokens

        self.dropouts = nn.ModuleList([nn.Dropout(p) for p in (0.1, 0.2, 0.3, 0.4, 0.5)])
        self.start_proj = nn.Sequential(nn.Linear(hidden_size, proj_dim), nn.GELU(), nn.LayerNorm(proj_dim))
        self.end_proj = nn.Sequential(nn.Linear(hidden_size, proj_dim), nn.GELU(), nn.LayerNorm(proj_dim))
        self.start_bias = nn.Linear(hidden_size, 1)
        self.end_bias = nn.Linear(hidden_size, 1)
        self.len_bias = nn.Parameter(torch.zeros(max_span_tokens))
        self.null_head = nn.Sequential(
            nn.Linear(hidden_size, proj_dim),
            nn.GELU(),
            nn.LayerNorm(proj_dim),
            nn.Linear(proj_dim, 1),
        )

    def _score_once(self, h: torch.Tensor):
        # h: [B, L, H]
        W = self.max_span_tokens
        hs = self.start_proj(h)                      # [B, L, D]
        he = self.end_proj(h)                        # [B, L, D]
        sb = self.start_bias(h).squeeze(-1)          # [B, L]
        eb = self.end_bias(h).squeeze(-1)            # [B, L]
        null_sc = self.null_head(h[:, 0, :])         # [B, 1]

        # Окно [i, i + W - 1] через padding справа + unfold
        he_pad = F.pad(he, (0, 0, 0, W - 1))         # [B, L + W - 1, D]
        he_win = he_pad.unfold(1, W, 1).transpose(2, 3)  # [B, L, W, D]
        eb_pad = F.pad(eb, (0, W - 1))               # [B, L + W - 1]
        eb_win = eb_pad.unfold(1, W, 1)              # [B, L, W]

        dot = (hs.unsqueeze(2) * he_win).sum(dim=-1) / math.sqrt(self.proj_dim)
        span_sc = sb.unsqueeze(2) + eb_win + dot + self.len_bias.view(1, 1, W)
        return null_sc, span_sc

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor):
        out = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        h = out.last_hidden_state
        if self.training:
            null_sum = None
            span_sum = None
            for dp in self.dropouts:
                ns, ss = self._score_once(dp(h))
                null_sum = ns if null_sum is None else (null_sum + ns)
                span_sum = ss if span_sum is None else (span_sum + ss)
            inv = 1.0 / len(self.dropouts)
            return null_sum * inv, span_sum * inv
        return self._score_once(h)

    def save_checkpoint(self, save_dir: Path, tokenizer, meta: dict):
        save_dir.mkdir(parents=True, exist_ok=True)
        self.encoder.config.save_pretrained(save_dir)
        tokenizer.save_pretrained(save_dir)
        torch.save(self.state_dict(), save_dir / "joint_model.pt")
        (save_dir / "joint_meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")

    @classmethod
    def load_checkpoint(cls, ckpt_dir: Path, device):
        meta = json.loads((ckpt_dir / "joint_meta.json").read_text(encoding="utf-8"))
        cfg = AutoConfig.from_pretrained(ckpt_dir)
        encoder = AutoModel.from_config(cfg)
        model = cls(
            encoder=encoder,
            hidden_size=cfg.hidden_size,
            proj_dim=meta["proj_dim"],
            max_span_tokens=meta["max_span_tokens"],
        )
        sd = torch.load(ckpt_dir / "joint_model.pt", map_location="cpu", weights_only=True)
        model.load_state_dict(sd)
        return model.to(device), meta


class ModelEMA:
    """Exponential Moving Average весов на CPU (не занимает VRAM, стабилизирует чекпоинт)."""

    def __init__(self, model: nn.Module, decay: float = 0.998):
        self.decay = decay
        self.step = 0
        self.shadow = {k: v.detach().float().cpu().clone() for k, v in model.state_dict().items()}

    @torch.no_grad()
    def update(self, model: nn.Module):
        self.step += 1
        d = min(self.decay, (1.0 + self.step) / (10.0 + self.step))
        for k, v in model.state_dict().items():
            if v.dtype.is_floating_point:
                self.shadow[k].mul_(d).add_(v.detach().float().cpu(), alpha=1.0 - d)
            else:
                self.shadow[k].copy_(v.detach().cpu())

    def apply_to(self, model: nn.Module):
        backup = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        model.load_state_dict({k: v.to(dtype=backup[k].dtype) for k, v in self.shadow.items()})
        return backup

    @staticmethod
    def restore(model: nn.Module, backup: dict):
        model.load_state_dict(backup)


def collate_batch_joint(items, indices, pad_id: int, device):
    max_len = max(len(items[i]["input_ids"]) for i in indices)
    bsz = len(indices)
    input_ids = torch.full((bsz, max_len), pad_id, dtype=torch.long)
    attention_mask = torch.zeros((bsz, max_len), dtype=torch.long)
    msg_ids = torch.zeros((bsz, max_len), dtype=torch.long)
    gold_spans_list = []
    verticals = []

    for b, idx in enumerate(indices):
        it = items[idx]
        L = len(it["input_ids"])
        input_ids[b, :L] = torch.tensor(it["input_ids"], dtype=torch.long)
        attention_mask[b, :L] = 1
        msg_ids[b, :L] = torch.tensor(it["msg_ids"], dtype=torch.long)
        gold_spans_list.append(it["gold_spans"])
        verticals.append(it["vertical"])

    return (
        input_ids.to(device, non_blocking=True),
        attention_mask.to(device, non_blocking=True),
        msg_ids.to(device, non_blocking=True),
        gold_spans_list,
        verticals,
    )


def build_valid_span_mask(msg_ids: torch.Tensor, max_span_tokens: int) -> torch.Tensor:
    """True для всех пар (i, i+d), где оба токена принадлежат одной реплике покупателя."""
    pad = F.pad(msg_ids, (0, max_span_tokens - 1), value=0)
    win = pad.unfold(1, max_span_tokens, 1)  # [B, L, W]
    return (msg_ids.unsqueeze(2) > 0) & (win == msg_ids.unsqueeze(2))


def compute_joint_loss(
    null_sc: torch.Tensor,
    span_sc: torch.Tensor,
    msg_ids: torch.Tensor,
    gold_spans_list: list,
    aux_bce_weight: float = 0.3,
    span_smooth: float = 0.0,
    bce_smooth: float = 0.0,
    return_log_p: bool = False,
):
    """Joint Softmax (Multi-Occurrence Marginal Loss) + вспомогательный has_price BCE loss."""
    B, L, W = span_sc.shape
    valid_mask = build_valid_span_mask(msg_ids, W)                 # [B, L, W]
    flat_spans = span_sc.float().reshape(B, L * W)
    flat_valid = valid_mask.reshape(B, L * W)
    masked_spans = flat_spans.masked_fill(~flat_valid, float("-inf"))

    all_logits = torch.cat([null_sc.float(), masked_spans], dim=1)  # [B, 1 + L*W]
    log_p = F.log_softmax(all_logits, dim=-1)

    losses = []
    is_pos = torch.zeros(B, device=null_sc.device, dtype=torch.float32)
    for b, g_list in enumerate(gold_spans_list):
        if not g_list:
            nll = -log_p[b, 0]
        else:
            is_pos[b] = 1.0
            idxs = [1 + s * W + (e - s) for s, e in g_list]
            idx_t = torch.tensor(idxs, device=null_sc.device, dtype=torch.long)
            nll = -torch.logsumexp(log_p[b, idx_t], dim=0)
            if span_smooth > 0.0:
                # Сглаживание только по валидным спанам (не перекашивает NONE)
                vm = flat_valid[b]
                denom = vm.sum().clamp(min=1).float()
                sp_lp = log_p[b, 1:].masked_fill(~vm, 0.0)
                smooth_l = -sp_lp.sum() / denom
                nll = (1.0 - span_smooth) * nll + span_smooth * smooth_l
        losses.append(nll)
    loss_per = torch.stack(losses)

    if aux_bce_weight > 0.0:
        # Точный логит наличия цены: log P(any_span) - log P(NONE) = logsumexp(valid_spans) - null_sc
        has_valid = flat_valid.any(dim=-1)
        # Если в чате нет ни одного токена покупателя (редкий случай), заменяем -inf на -20
        safe_lse = torch.where(
            has_valid,
            torch.logsumexp(torch.where(has_valid.unsqueeze(1), masked_spans, torch.zeros_like(masked_spans)), dim=-1),
            torch.full((B,), -20.0, device=null_sc.device, dtype=torch.float32),
        )
        has_price_logit = safe_lse - null_sc.float().squeeze(-1)
        target_bce = is_pos * (1.0 - 2.0 * bce_smooth) + bce_smooth if bce_smooth > 0.0 else is_pos
        bce = F.binary_cross_entropy_with_logits(has_price_logit, target_bce, reduction="none")
        loss_per = loss_per + aux_bce_weight * bce

    if return_log_p:
        valid_all = torch.cat([torch.ones((B, 1), dtype=torch.bool, device=null_sc.device), flat_valid], dim=1)
        return loss_per, log_p, valid_all
    return loss_per


def compute_rdrop_kl(log_p1: torch.Tensor, log_p2: torch.Tensor, valid_all: torch.Tensor) -> torch.Tensor:
    """Симметричная KL-дивергенция по всем валидным спанам и NONE без NaN на -inf позициях."""
    p1 = log_p1.exp().masked_fill(~valid_all, 0.0)
    p2 = log_p2.exp().masked_fill(~valid_all, 0.0)
    lp1 = log_p1.masked_fill(~valid_all, 0.0)
    lp2 = log_p2.masked_fill(~valid_all, 0.0)
    kl_12 = (p1 * (lp1 - lp2)).sum(dim=-1)
    kl_21 = (p2 * (lp2 - lp1)).sum(dim=-1)
    return 0.5 * (kl_12 + kl_21)


@torch.no_grad()
def predict_items_joint(model: JointSpanModel, items, pad_id: int, device, max_tokens: int = 8192, max_batch: int = 32):
    model.eval()
    W = model.max_span_tokens
    batches = make_length_batches(items, max_tokens=max_tokens, max_batch=max_batch, shuffle=False)
    results = [None] * len(items)

    for indices in batches:
        input_ids, attention_mask, msg_ids, _, _ = collate_batch_joint(items, indices, pad_id, device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            null_sc, span_sc = model(input_ids=input_ids, attention_mask=attention_mask)

        valid_mask = build_valid_span_mask(msg_ids, W)
        B, L, _ = span_sc.shape
        masked_spans = span_sc.float().masked_fill(~valid_mask, float("-inf"))
        null_f = null_sc.float().squeeze(-1)  # [B]

        # log-softmax по всему пространству (NONE + все валидные спаны)
        flat_spans = masked_spans.reshape(B, L * W)
        all_logits = torch.cat([null_f.unsqueeze(1), flat_spans], dim=1)
        all_lp = F.log_softmax(all_logits, dim=-1)

        # Берём top-16 спанов на GPU, чтобы декодирование в Python было мгновенным
        k_top = min(16, L * W)
        top_vals, top_idx = torch.topk(flat_spans, k=k_top, dim=-1)
        top_lps = all_lp[:, 1:].gather(1, top_idx)

        top_vals_np = top_vals.cpu().numpy()
        top_idx_np = top_idx.cpu().numpy()
        top_lps_np = top_lps.cpu().numpy()
        null_sc_np = null_f.cpu().numpy()
        null_lp_np = all_lp[:, 0].cpu().numpy()

        for b, idx in enumerate(indices):
            it = items[idx]
            offs = it["offsets"]
            ft = it["full_text"]
            n_sc = float(null_sc_np[b])
            n_lp = float(null_lp_np[b])

            # Суммируем вероятности всех вхождений одинакового текста спана
            span_prob_sum = {}
            span_best_sc = {}
            for r_k in range(k_top):
                sc = float(top_vals_np[b, r_k])
                if not math.isfinite(sc):
                    break
                fidx = int(top_idx_np[b, r_k])
                i = fidx // W
                d = fidx % W
                j = i + d
                txt = clean_span_text(ft[offs[i][0]:offs[j][1]])
                if txt == "NONE" or "\n" in txt:
                    continue
                p_val = math.exp(float(top_lps_np[b, r_k]))
                span_prob_sum[txt] = span_prob_sum.get(txt, 0.0) + p_val
                if txt not in span_best_sc or sc > span_best_sc[txt]:
                    span_best_sc[txt] = sc

            if not span_prob_sum:
                best_span = "NONE"
                margin = -1e4
                probs = {"NONE": 1.0}
                best_sc = -1e4
            else:
                # Берём текст с наибольшей суммарной вероятностью (согласовано с Multi-Occurrence)
                best_span = max(span_prob_sum.items(), key=lambda kv: kv[1])[0]
                best_p = max(span_prob_sum[best_span], 1e-12)
                null_p = max(math.exp(n_lp), 1e-12)
                # margin в лог-шкале: log(P_total(best_span) / P(NONE))
                margin = math.log(best_p) - math.log(null_p)
                best_sc = span_best_sc[best_span]

                top5 = sorted(span_prob_sum.items(), key=lambda kv: kv[1], reverse=True)[:5]
                probs = {"NONE": round(null_p, 5)}
                for k_txt, v_p in top5:
                    probs[k_txt] = round(v_p, 5)

            results[idx] = {
                "best_span": best_span,
                "margin": round(margin, 4),
                "null_score": round(n_sc, 4),
                "span_score": round(best_sc, 4),
                "probs": probs,
            }
    return results


def apply_threshold(df_base: pd.DataFrame, results: list, global_thr: float = 0.0, thrs_dict: dict = None) -> pd.DataFrame:
    out = df_base.copy()
    out["best_span"] = [r["best_span"] for r in results]
    out["margin"] = [r["margin"] for r in results]
    preds = []
    for v, r in zip(out["vertical"], results):
        thr = thrs_dict.get(v, global_thr) if thrs_dict else global_thr
        preds.append(r["best_span"] if r["margin"] > thr else "NONE")
    out["pred"] = preds
    return out


def eval_global_threshold_cv(df_eval: pd.DataFrame, n_splits: int = 5):
    """Подбирает один глобальный порог margin с 5-fold OOF проверкой (без подглядывания)."""
    grid = np.linspace(-3.0, 3.0, 61)

    def find_best(d_sub):
        best_f1, best_t = -1.0, 0.0
        for t in grid:
            d = d_sub.copy()
            d["pred"] = [s if m > t else "NONE" for s, m in zip(d["best_span"], d["margin"])]
            sc, _ = macro_f1(d, verbose=False)
            if sc > best_f1:
                best_f1, best_t = sc, float(t)
        return round(best_t, 2), best_f1

    full_t, full_f1 = find_best(df_eval)

    # Стратифицированная по вертикалям 5-fold OOF проверка
    oof_preds = [""] * len(df_eval)
    rng = np.random.RandomState(42)
    fold_ids = np.zeros(len(df_eval), dtype=int)
    for v in VERTICALS:
        idxs = df_eval.index[df_eval.vertical == v].to_numpy().copy()
        rng.shuffle(idxs)
        for fi, part in enumerate(np.array_split(idxs, n_splits)):
            fold_ids[part] = fi

    for fi in range(n_splits):
        tr_mask = fold_ids != fi
        va_idxs = np.where(fold_ids == fi)[0]
        t_f, _ = find_best(df_eval.iloc[tr_mask])
        for idx in va_idxs:
            oof_preds[idx] = df_eval.at[idx, "best_span"] if df_eval.at[idx, "margin"] > t_f else "NONE"

    d_oof = df_eval.copy()
    d_oof["pred"] = oof_preds
    oof_f1, _ = macro_f1(d_oof, verbose=False)
    return full_t, full_f1, oof_f1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--revision", default=DEFAULT_REV)
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--lr", type=float, default=2.5e-5, help="LR для энкодера")
    ap.add_argument("--head-lr", type=float, default=2e-4, help="LR для Joint Span головы")
    ap.add_argument("--weight-decay", type=float, default=0.02)
    ap.add_argument("--proj-dim", type=int, default=256)
    ap.add_argument("--max-span-tokens", type=int, default=12)
    ap.add_argument("--max-length", type=int, default=1536)
    ap.add_argument("--max-tokens", type=int, default=4096)
    ap.add_argument("--max-batch", type=int, default=16)
    ap.add_argument("--target-batch", type=int, default=16)
    ap.add_argument("--services-weight", type=float, default=2.0)
    ap.add_argument("--realty-weight", type=float, default=1.3)
    ap.add_argument("--aux-bce-weight", type=float, default=0.3)
    ap.add_argument("--span-smooth", type=float, default=0.0)
    ap.add_argument("--bce-smooth", type=float, default=0.0, help="симметричное сглаживание has_price BCE (0.02 против переуверенных логитов)")
    ap.add_argument("--enc-dropout", type=float, default=0.0, help="включить attention/mlp/embedding dropout внутри RuModernBERT (по умолчанию там 0.0)")
    ap.add_argument("--rdrop-alpha", type=float, default=0.0, help="вес симметричного R-Drop KL (например 0.5)")
    ap.add_argument("--ema-decay", type=float, default=0.998)
    ap.add_argument("--best-ema-only", action="store_true", help="сохранять best-чекпоинт только из EMA-оценок")
    ap.add_argument("--num-hint", action="store_true", help="добавлять в шапку чата отсортированные числа покупателя")
    ap.add_argument("--eval-half-epoch", action="store_true")
    ap.add_argument("--train-full", action="store_true", help="обучить на train+val без валидации (для финального сабмита)")
    ap.add_argument("--limit-train", type=int, default=0)
    ap.add_argument("--limit-val", type=int, default=0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out-dir", default="runs/joint_rumodernbert_v1")
    ap.add_argument("--eval-only", action="store_true")
    ap.add_argument("--ckpt", default="")
    ap.add_argument("--split", default="val")
    ap.add_argument("--thr", type=float, default=0.0, help="единый порог margin на инференсе")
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
        model, meta = JointSpanModel.load_checkpoint(ckpt_dir, device)
        df = pd.read_csv(ROOT / "data" / f"{a.split}.csv", dtype=str, keep_default_na=False)
        use_num_hint = bool(meta.get("num_hint", a.num_hint))
        items = encode_dataset_multi(
            df, tok, max_length=meta.get("max_length", a.max_length),
            max_span_tokens=meta["max_span_tokens"], is_train=False, use_num_hint=use_num_hint,
        )
        t0 = time.time()
        res = predict_items_joint(model, items, tok.pad_token_id, device)
        dt = time.time() - t0
        print(f"Inference {a.split} ({len(df)} chats): {dt:.1f}s ({len(df)/dt:.1f} chats/s)", flush=True)
        out_df = apply_threshold(df.drop(columns=["payload"]), res, global_thr=a.thr)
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
    enc_cfg = AutoConfig.from_pretrained(a.model, revision=rev)
    if a.enc_dropout > 0.0:
        for attr in ("attention_dropout", "mlp_dropout", "embedding_dropout"):
            if hasattr(enc_cfg, attr):
                setattr(enc_cfg, attr, a.enc_dropout)
        print(
            f"Encoder dropout enabled: attention={getattr(enc_cfg, 'attention_dropout', None)}, "
            f"mlp={getattr(enc_cfg, 'mlp_dropout', None)}, embedding={getattr(enc_cfg, 'embedding_dropout', None)}",
            flush=True,
        )
    encoder = AutoModel.from_pretrained(a.model, revision=rev, config=enc_cfg)
    model = JointSpanModel(
        encoder=encoder,
        hidden_size=encoder.config.hidden_size,
        proj_dim=a.proj_dim,
        max_span_tokens=a.max_span_tokens,
    ).to(device)

    df_tr = pd.read_csv(ROOT / "data" / "train.csv", dtype=str, keep_default_na=False)
    df_va = pd.read_csv(ROOT / "data" / "val.csv", dtype=str, keep_default_na=False)
    if a.train_full:
        df_tr = pd.concat([df_tr, df_va], ignore_index=True)
        print(f"TRAIN FULL mode: {len(df_tr)} chats (train + val)", flush=True)
    if a.limit_train:
        df_tr = df_tr.sample(min(len(df_tr), a.limit_train), random_state=a.seed).reset_index(drop=True)
    if a.limit_val:
        df_va = df_va.sample(min(len(df_va), a.limit_val), random_state=a.seed).reset_index(drop=True)

    print(f"Encoding train (num_hint={a.num_hint})...", flush=True)
    tr_items = encode_dataset_multi(
        df_tr, tok, max_length=a.max_length, max_span_tokens=a.max_span_tokens,
        is_train=True, use_num_hint=a.num_hint,
    )
    va_items = None
    if not a.train_full:
        print(f"Encoding val (num_hint={a.num_hint})...", flush=True)
        va_items = encode_dataset_multi(
            df_va, tok, max_length=a.max_length, max_span_tokens=a.max_span_tokens,
            is_train=False, use_num_hint=a.num_hint,
        )

    est_steps_per_epoch = max(1, math.ceil(len(tr_items) / a.target_batch))
    total_steps = est_steps_per_epoch * a.epochs
    warmup_steps = int(total_steps * 0.1)
    print(f"opt_steps ~{est_steps_per_epoch}/ep, total ~{total_steps}, warmup ~{warmup_steps}", flush=True)

    no_decay = ("bias", "LayerNorm.weight", "norm.weight", "len_bias")
    enc_decay, enc_nodecay, head_decay, head_nodecay = [], [], [], []
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        is_enc = n.startswith("encoder.")
        is_nd = any(nd in n for nd in no_decay)
        if is_enc and not is_nd:
            enc_decay.append(p)
        elif is_enc and is_nd:
            enc_nodecay.append(p)
        elif not is_enc and not is_nd:
            head_decay.append(p)
        else:
            head_nodecay.append(p)

    optimizer = torch.optim.AdamW([
        {"params": enc_decay, "lr": a.lr, "weight_decay": a.weight_decay},
        {"params": enc_nodecay, "lr": a.lr, "weight_decay": 0.0},
        {"params": head_decay, "lr": a.head_lr, "weight_decay": a.weight_decay},
        {"params": head_nodecay, "lr": a.head_lr, "weight_decay": 0.0},
    ])
    scheduler = get_cosine_schedule_with_warmup(optimizer, warmup_steps, total_steps)
    ema = ModelEMA(model, decay=a.ema_decay) if a.ema_decay > 0.0 else None

    v_weights = {
        "Goods": 1.0,
        "Transport": 1.0,
        "Realty": a.realty_weight,
        "Services": a.services_weight,
    }
    meta = {
        "model": a.model,
        "revision": rev,
        "proj_dim": a.proj_dim,
        "max_span_tokens": a.max_span_tokens,
        "max_length": a.max_length,
        "v_weights": v_weights,
        "aux_bce_weight": a.aux_bce_weight,
        "bce_smooth": a.bce_smooth,
        "enc_dropout": a.enc_dropout,
        "rdrop_alpha": a.rdrop_alpha,
        "ema_decay": a.ema_decay,
        "num_hint": a.num_hint,
    }

    best_f1 = -1.0
    best_res = None

    def run_val(tag: str, use_ema: bool = False):
        nonlocal best_f1, best_res
        backup = ema.apply_to(model) if (use_ema and ema is not None) else None
        t_val = time.time()
        res = predict_items_joint(model, va_items, tok.pad_token_id, device)
        val_df = apply_threshold(df_va.drop(columns=["payload"]), res, global_thr=0.0)
        label = f"{tag} [EMA]" if use_ema else tag
        print(f"\n--- Val [{label}] ---", flush=True)
        score, _ = macro_f1(val_df, verbose=True)
        print(error_types(val_df).to_string(), flush=True)
        print(f"  val eval: {time.time() - t_val:.1f}s ({len(df_va)/(time.time()-t_val):.1f} chats/s)", flush=True)
        can_save = (not a.best_ema_only) or (ema is None) or use_ema
        if can_save and score > best_f1:
            best_f1 = score
            best_res = res
            best_dir = out_dir / "best"
            meta_save = dict(meta, best_tag=label, best_val_f1_zero=round(best_f1, 4))
            model.save_checkpoint(best_dir, tok, meta_save)
            val_df.to_csv(out_dir / "val_pred_zero.csv", index=False)
            with (out_dir / "val_probs.jsonl").open("w", encoding="utf-8") as f:
                for cid, r in zip(val_df["chat_id"], res):
                    f.write(json.dumps({"chat_id": cid, "probs": r["probs"]}, ensure_ascii=False) + "\n")
            print(f"  >>> NEW BEST macro-F1 (thr=0): {best_f1:.4f} ({label} -> {best_dir})", flush=True)
        if backup is not None:
            ModelEMA.restore(model, backup)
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
            input_ids, attention_mask, msg_ids, gold_spans_list, verticals = collate_batch_joint(
                tr_items, indices, tok.pad_token_id, device
            )
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                if a.rdrop_alpha > 0.0:
                    null_sc1, span_sc1 = model(input_ids=input_ids, attention_mask=attention_mask)
                    null_sc2, span_sc2 = model(input_ids=input_ids, attention_mask=attention_mask)
                    loss_per1, lp1, valid_all = compute_joint_loss(
                        null_sc1, span_sc1, msg_ids, gold_spans_list,
                        aux_bce_weight=a.aux_bce_weight, span_smooth=a.span_smooth,
                        bce_smooth=a.bce_smooth, return_log_p=True,
                    )
                    loss_per2, lp2, _ = compute_joint_loss(
                        null_sc2, span_sc2, msg_ids, gold_spans_list,
                        aux_bce_weight=a.aux_bce_weight, span_smooth=a.span_smooth,
                        bce_smooth=a.bce_smooth, return_log_p=True,
                    )
                    kl_per = compute_rdrop_kl(lp1, lp2, valid_all)
                    loss_per = 0.5 * (loss_per1 + loss_per2) + a.rdrop_alpha * kl_per
                else:
                    null_sc, span_sc = model(input_ids=input_ids, attention_mask=attention_mask)
                    loss_per = compute_joint_loss(
                        null_sc, span_sc, msg_ids, gold_spans_list,
                        aux_bce_weight=a.aux_bce_weight, span_smooth=a.span_smooth, bce_smooth=a.bce_smooth,
                    )
                w = torch.tensor([v_weights.get(v, 1.0) for v in verticals], device=device, dtype=loss_per.dtype)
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
                if ema is not None:
                    ema.update(model)
                acc_samples = 0

            if bi % 250 == 0 or bi == len(batches):
                print(
                    f"  ep {ep}/{a.epochs} batch {bi}/{len(batches)} "
                    f"loss={running_loss / seen_samples:.4f} lr={scheduler.get_last_lr()[0]:.2e} "
                    f"({time.time() - t0:.0f}s)",
                    flush=True,
                )

            if not a.train_full and a.eval_half_epoch and bi == mid_batch and len(batches) >= 20:
                run_val(f"ep {ep - 0.5:.1f}", use_ema=False)
                if ema is not None and ep >= 2:
                    run_val(f"ep {ep - 0.5:.1f}", use_ema=True)

        if not a.train_full:
            run_val(f"ep {ep}", use_ema=False)
            if ema is not None:
                run_val(f"ep {ep}", use_ema=True)

    if a.train_full:
        if ema is not None:
            ema.apply_to(model)
        best_dir = out_dir / "best"
        model.save_checkpoint(best_dir, tok, dict(meta, train_full=True, epochs=a.epochs))
        print(f"Saved TRAIN_FULL checkpoint (EMA={ema is not None}) to {best_dir}", flush=True)
        return

    if best_res is not None:
        val_best = apply_threshold(df_va.drop(columns=["payload"]), best_res, global_thr=0.0)
        best_t, tuned_f1, oof_f1 = eval_global_threshold_cv(val_best)
        print("\n=== Итог лучшего чекпоинта (Joint Span) ===", flush=True)
        print(f"macro-F1 (thr=0.0):          {best_f1:.4f}", flush=True)
        print(f"macro-F1 (5-fold CV global): {oof_f1:.4f}", flush=True)
        print(f"macro-F1 (global thr={best_t:+.2f}): {tuned_f1:.4f}", flush=True)
        (out_dir / "global_thr.json").write_text(json.dumps({"global_thr": best_t, "oof_f1": round(oof_f1, 4)}, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
