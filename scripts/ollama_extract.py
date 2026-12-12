"""Локальный прогон zero-shot LLM через Ollama (например, qwen3.5:4b) с кэшем в .cache_ollama/.

Использует тот же промпт SYSTEM и clean(), что и scripts/llm_extract.py.

Пример:
    python scripts/ollama_extract.py --split val --model qwen3.5:4b --out runs/val_full_qwen35_4b.csv
"""
import argparse
import hashlib
import json
import os
import re
import sys
import time
import urllib.request
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from llm_extract import ROOT, SYSTEM, clean, make_batches, parse_json

CACHE = ROOT / ".cache_ollama"
CACHE.mkdir(exist_ok=True)

SYSTEM_V2 = """Ты извлекаешь максимальную цену покупателя (П) из чатов Авито с продавцом (С).

ГЛАВНОЕ ПРАВИЛО:
Если покупатель (П) сам назвал сумму, за которую готов купить/снять товар или услугу — верни эту сумму ДОСЛОВНО из текста П.
Обязательно считаются ценой покупателя:
- короткие вопросы-предложения с суммой: «70?», «Здравствуйте 180?», «За 1200 отдадите?», «За 35т сдадите?», «100 интересно?» -> ЭТО ЦЕНА, НЕ возвращай NONE!
- прямое предложение или бюджет: «за 500 забрал бы», «бюджет 1.800», «230 тыс на руках»;
- в объявлениях о выкупе/скупке цена, которую назвал П («за 18к выкупите?», «отдам за 50.000»), тоже считается.
Если П назвал несколько цен, верни САМУЮ ВЫСОКУЮ. Для диапазона («5,8-6», «3,7-3,8») верни только верхнюю границу («6», «3,8»).
Предложение П считается, даже если С отказал или не ответил.

Возвращай NONE ТОЛЬКО если П своей цены не предлагал:
- П просто спрашивает цену или торг («сколько стоит?», «торг есть?», «какая крайняя цена?»);
- П уточняет цену из объявления продавца («каждая позиция стоит 150 руб?», «у вас правильная цена 19млн?»);
- цену называл только С, а П сказал «дорого» или «ок» без своей суммы;
- сумма скидки, доставки, ремонта («350 ремонта»), покупка в прошлом («купили за 30»);
- доплата при обмене («обмен с доплатой 6к» -> NONE);
- ежемесячный платёж по рассрочке («рассрочка по 40 т.р. в месяц» -> NONE). Но месячная цена АРЕНДЫ считается («сниму за 25 в месяц» -> 25 в месяц);
- размеры, площади, диаметры, модели, годы («78 кВ», «14 лето», «таета 120» -> NONE).

ФОРМАТ ОТВЕТА:
- Копируй сумму ДОСЛОВНО из реплики П, включая валюту и разрядность рядом с числом («15000 рублей», «620 000 руб», «70 тысяч рублей», «3 к», «Миллион»). НЕ отбрасывай «рублей/руб/тыс/к» и НЕ переводи слова в цифры.
- Убирай слова «за», «до», «максимум» перед суммой и «?» в конце. Не добавляй «наличными».

Примеры:
П: Здравствуйте, за 1200 отдадите? / С: Нет -> 1200
П: Здравствуйте 180? / С: 210 минимум -> 180
П: За 15000 рублей заберу сегодня -> 15000 рублей
П: 5,8-6 готовы рассмотреть? / С: нет -> 6
П: 700? / С: мало / П: 710? / С: 750 край -> 710
П: Добрый вечер! Подскажите, каждая позиция стоит 150 руб? / С: 1400 -> NONE
П: Обмен на айфон с моей доплатой 6к? -> NONE
П: Рассмотрите рассрочку по 40 т.р. в месяц? -> NONE

Тебе придёт несколько чатов «### CHAT <номер>».
Верни ТОЛЬКО JSON вида {"<номер>": "<цена или NONE>", ...} для всех номеров без пояснений."""

UNIT_RE = re.compile(r"^[ \t\xa0]*(рублей|руб|тысяч|тыс|млн|т\.?\s*р\.?|₽|к(?![а-яёa-z]))", re.I)

WORD_NUM_RE = re.compile(
    r"(\d|миллион|мильон|лям|тысяч|тыщ|сотку|сотк|косар|рубл|пол\s*цен|десятк|"
    r"двадцат|тридцат|сорок|пятдес|пятьдес|шестдес|семдес|восемдес|девяност|"
    r"сто\b|двести|триста|четыреста|пятьсот|шестьсот|семьсот|восемьсот|девятьсот|"
    r"полтор|пару\s+т|один\b|два\b|три\b|четыр|пят|шест|сем|восем|девят)",
    re.I,
)

CAND_RE = re.compile(
    r"(?:(?<!\d)\d+(?:[.,\s\xa0']\d+)*(?:[ \t\xa0]*(?:тысяч|тыс\.?|млн\.?|мил\.?|т\.?\s*р\.?|тр|рублей|руб\.?|р\.?|₽|к(?![а-яёa-z])))*|"
    r"\b(?:миллион\w*|мильон\w*|лям\w*|сотку|сотка|косар\w*|пятьсот\s+тысяч|пол\s*цены)\b)",
    re.I,
)

SYSTEM_V3 = """Извлеки максимальную цену, которую ПОКУПАТЕЛЬ (П) сам предложил за товар или услугу в чате Авито.
Для каждого чата уже выписаны числа-кандидаты из реплик П. Выбери нужное число ДОСЛОВНО (с его валютой/разрядностью) или верни NONE.

Правила:
1. Предложение П ("за 1200 отдадите?", "180?", "45 заберу", "бюджет 230 тыс") -> верни эту сумму (если их несколько, самую высокую; для диапазона "6-7 тыс" -> "7 тыс").
2. НЕ цена (-> NONE): цена только от продавца (С); вопрос про цену объявления ("каждая стоит 150 руб?"); доплата при обмене; платёж по рассрочке; доставка/скидка/ремонт; размеры, годы, модели, этажи.
3. Не включай слова "за", "до", "максимум", "наличными" и "?".

Ответь ТОЛЬКО JSON: {"0": "<цена или NONE>", "1": ...}."""


def has_buyer_number(payload):
    msgs = json.loads(payload)
    b = " ".join(m["text"] for m in msgs if not m["side"])
    return bool(WORD_NUM_RE.search(b))


def extract_candidates(payload):
    msgs = json.loads(payload)
    cands = []
    for m in msgs:
        if m["side"]:
            continue
        for mm in CAND_RE.finditer(m["text"]):
            s = mm.group(0).strip()
            if s and s not in cands:
                cands.append(s)
    return cands[:12]


def extend_unit(pred, payload):
    """Дотягивает валюту/разрядность справа по реплике покупателя, если 4B её обрезала."""
    if pred == "NONE":
        return "NONE"
    msgs = json.loads(payload)
    for m in msgs:
        if m["side"]:
            continue
        t = m["text"]
        idx = t.find(pred)
        if idx == -1:
            continue
        cur = pred
        while True:
            mm = UNIT_RE.match(t[idx + len(cur):])
            if not mm:
                break
            cur += mm.group(0)
        if cur != pred:
            if cur.endswith("."):
                u = re.split(r"[\s\d]+", cur)[-1]
                if u.count(".") < 2:
                    cur = cur[:-1].rstrip()
            return cur
    return pred


def cache_file(model, user, think, system_prompt):
    key = hashlib.sha1(f"{model}|{think}|{system_prompt}|{user}".encode()).hexdigest()
    return CACHE / f"{key}.json"


def call_ollama(model, user, system_prompt, host="http://127.0.0.1:11434", think=False, num_ctx=8192):
    cf = cache_file(model, user, think, system_prompt)
    if cf.exists():
        try:
            return json.loads(cf.read_text(encoding="utf-8")), True
        except Exception:
            cf.unlink(missing_ok=True)

    url = f"{host.rstrip('/')}/api/chat"
    body = {
        "model": model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user},
        ],
        "stream": False,
        "format": "json",
        "think": think,
        "options": {
            "temperature": 0.0,
            "num_ctx": num_ctx,
        },
    }
    req = urllib.request.Request(
        url,
        data=json.dumps(body).encode("utf-8"),
        method="POST",
        headers={"Content-Type": "application/json"},
    )
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=300) as r:
        resp = json.loads(r.read().decode("utf-8"))
    dt = time.time() - t0
    msg = resp.get("message", {})
    out = {
        "text": msg.get("content", ""),
        "elapsed": round(dt, 3),
        "prompt_eval_count": resp.get("prompt_eval_count", 0),
        "eval_count": resp.get("eval_count", 0),
    }
    tmp = cf.with_suffix(".tmp")
    tmp.write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, cf)
    return out, False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="val")
    ap.add_argument("--n", type=int, default=0, help="0 = весь сплит; иначе стратифицированная выборка")
    ap.add_argument("--model", default="qwen3.5:4b")
    ap.add_argument("--batch-chars", type=int, default=2000)
    ap.add_argument("--prompt", choices=["v1", "v2", "v3"], default="v1")
    ap.add_argument("--extend-unit", action="store_true", help="дотягивать валюту/разрядность справа по тексту П")
    ap.add_argument("--prefilter", action="store_true", help="чаты без цифр/числительных у П сразу в NONE")
    ap.add_argument("--think", action="store_true", help="включить рассуждения (по умолчанию выключены)")
    ap.add_argument("--num-ctx", type=int, default=8192)
    ap.add_argument("--host", default="http://127.0.0.1:11434")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    system_prompt = {"v1": SYSTEM, "v2": SYSTEM_V2, "v3": SYSTEM_V3}[a.prompt]

    df = pd.read_csv(ROOT / "data" / f"{a.split}.csv", dtype=str, keep_default_na=False)
    if a.n:
        df = pd.concat(
            [d.sample(min(len(d), a.n // 4), random_state=0) for _, d in df.groupby("vertical")]
        )
    df = df.reset_index(drop=True)

    preds, raw = {}, {}
    active_idx = []
    for i, r in df.iterrows():
        if a.prefilter and not has_buyer_number(r.payload):
            raw[i] = "NONE"
            preds[i] = "NONE"
        else:
            active_idx.append(i)
    if a.prefilter:
        print(f"Префильтр отсёк {len(df) - len(active_idx)}/{len(df)} чатов (осталось {len(active_idx)})", flush=True)

    active_df = df.loc[active_idx]
    batches = list(make_batches(active_df, a.batch_chars))
    t0 = time.time()
    total_eval = 0
    total_elapsed = 0.0

    for bi, batch in enumerate(batches, 1):
        if a.prompt == "v3":
            chunks = []
            for k, (i, t) in enumerate(batch):
                cands = extract_candidates(df.at[i, "payload"])
                cline = f"Кандидаты П: {cands}\n" if cands else ""
                chunks.append(f"### CHAT {k}\n{cline}{t}")
            user = "\n\n".join(chunks)
        else:
            user = "\n\n".join(f"### CHAT {k}\n{t}" for k, (_, t) in enumerate(batch))
        out, cached = call_ollama(a.model, user, system_prompt, host=a.host, think=a.think, num_ctx=a.num_ctx)
        if not cached:
            total_eval += out.get("eval_count", 0)
            total_elapsed += out.get("elapsed", 0.0)
        try:
            ans = parse_json(out["text"])
        except Exception:
            ans = {}
            print(f"  батч {bi}: не распарсился JSON: {out['text'][:120]!r}", flush=True)
        for k, (i, _) in enumerate(batch):
            raw[i] = ans.get(str(k))
            p = clean(raw[i], df.at[i, "payload"])
            if a.extend_unit:
                p = extend_unit(p, df.at[i, "payload"])
            preds[i] = p
        if bi % 10 == 0 or bi == len(batches):
            tps = (total_eval / total_elapsed) if total_elapsed > 0 else 0
            print(f"батч {bi}/{len(batches)}, {time.time() - t0:.0f}s, ~{tps:.1f} tok/s", flush=True)

    df["raw"] = [raw.get(i) for i in df.index]
    df["pred"] = [preds.get(i, "NONE") for i in df.index]
    out_path = ROOT / a.out
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.drop(columns=["payload"]).to_csv(out_path, index=False)

    if "target" in df:
        from metric import error_types, macro_f1
        macro_f1(df)
        print(error_types(df).to_string())


if __name__ == "__main__":
    main()
