"""Извлечение максимальной цены покупателя через Gemini API (Gemma 4 31B и др.).

Чаты идут пачками по несколько штук в одном запросе, ответы кэшируются в .cache/,
так что повторный запуск не тратит лимиты.

Пример:
    python scripts/llm_extract.py --split val --n 300 --model gemma-4-31b-it --out runs/val_g31.csv
"""
import argparse
import hashlib
import json
import os
import re
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
CACHE = ROOT / ".cache"
CACHE.mkdir(exist_ok=True)

SYSTEM = """Ты размечаешь чаты покупателя (П) и продавца (С) с Авито.
Для каждого чата найди МАКСИМАЛЬНУЮ цену, за которую ПОКУПАТЕЛЬ готов купить товар или услугу.

Что считается ценой покупателя:
- прямое предложение покупателя («за 15 отдадите?», «700? сойдёмся?», «29 заберу»);
- бюджет, который он назвал («у меня максимум 12 тысяч», «230 тыс на руках»);
- сумма, которую он сам обозначил как приемлемую.
Если покупатель называл несколько таких цен, верни самую высокую. Для диапазона верни верхнюю границу.
Предложение покупателя считается, даже если продавец отказал или перестал отвечать.

Что НЕ считается:
- цены продавца, даже если покупатель ответил «дорого» или «ок» без своей суммы;
- вопросы о цене без своей суммы («сколько будет стоить?», «торг уместен?»);
- сумма скидки, стоимость доставки;
- обмен: доплата при обмене не цена, даже если покупатель сам её предложил («обмен с доплатой 3 мил» -> NONE);
- рассрочка: ежемесячный платёж и срок рассрочки не цена («по 40 т.р. в месяц» -> NONE).
  Но месячная цена АРЕНДЫ, которую предлагает арендатор, это цена («сниму за 25 в месяц» -> 25);
- числа, не являющиеся ценой (размеры, этажи, годы, модели, количество).
Если подходящей цены нет, верни NONE.

Формат ответа:
- Цену верни ДОСЛОВНО так, как она написана в сообщении покупателя: сохрани регистр, пробелы внутри суммы,
  валюту и обозначение разрядности («13 тысяч», «12,5к», «230 тыс», «350₽», «5.000»).
- НЕ включай слова «за», «до», «максимум», пробелы по краям и завершающий «?».
- Не пересчитывай и не нормализуй: если написано «710», ответ «710», а не «710000».

Примеры:
П: Здравствуйте. Подскажите, каждая позиция стоит 150 руб? / С: нет... отдам за 1400 / П: Я поняла, нужно подумать)
-> NONE (150 руб это уточнение цены продавца, а не предложение)
П: Добрый день . 700? Сойдемся ? / С: нужно добавить / П: 10 ? / П: 710 ? / С: 750 это будет минимум.
-> 710
П: Здравствуйте, за 200? / С: Нет / П: 230 тыс на руках, есть ли смысл занимать ваше время?
-> 230 тыс
П: 29 в течение часа заберу / С: 31 / П: 30 и по рукам ,? / П: Но щас только 30 у меня есть если честно
-> 30
П: Сколько будет стоить починить ? / С: 22000₽ / П: Что-то дорого очень мы купили его в июле за 30
-> NONE (30 это цена покупки в прошлом, а не предложение)

Тебе придёт несколько чатов, каждый начинается со строки «### CHAT <номер>».
Ответь ТОЛЬКО JSON-объектом вида {"<номер>": "<цена или NONE>", ...} для всех чатов, без пояснений."""


def load_env():
    for line in (ROOT / ".env").read_text(encoding="utf-8").splitlines():
        if "=" in line:
            k, v = line.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip())


def render_chat(payload, max_chars=6000):
    msgs = json.loads(payload)
    lines = [("С: " if m["side"] else "П: ") + m["text"].replace("\n", " ").strip() for m in msgs]
    text = "\n".join(lines)
    if len(text) > max_chars:  # длинные чаты: оставляем начало и конец
        text = text[: max_chars // 2] + "\n[...]\n" + text[-max_chars // 2:]
    return text


def cache_file(model, user, thinking):
    key = hashlib.sha1(f"{model}|{thinking}|{SYSTEM}|{user}".encode()).hexdigest()
    return CACHE / f"{key}.json"


def call_api(model, user, thinking=None, retries=15):
    cf = cache_file(model, user, thinking)
    if cf.exists():
        try:
            return json.loads(cf.read_text(encoding="utf-8")), True
        except Exception:  # битый файл от выключения посреди записи: спрашиваем заново
            cf.unlink(missing_ok=True)
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
    gen = {"temperature": 0.0, "responseMimeType": "application/json"}
    if thinking:
        gen["thinkingConfig"] = {"thinkingLevel": thinking}
    body = {
        "systemInstruction": {"parts": [{"text": SYSTEM}]},
        "contents": [{"role": "user", "parts": [{"text": user}]}],
        "generationConfig": gen,
    }
    req = urllib.request.Request(url, data=json.dumps(body).encode(), method="POST",
                                 headers={"Content-Type": "application/json",
                                          "x-goog-api-key": os.environ["GEMINI_API_KEY"]})
    for a in range(retries):
        try:
            with urllib.request.urlopen(req, timeout=180) as r:
                resp = json.loads(r.read())
            parts = resp["candidates"][0]["content"]["parts"]
            text = "".join(p.get("text", "") for p in parts if not p.get("thought"))
            out = {"text": text, "usage": resp.get("usageMetadata", {})}
            # атомарная запись: при выключении ПК файл либо целый, либо его нет
            tmp = cf.with_suffix(f".{threading.get_ident()}.tmp")
            tmp.write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")
            os.replace(tmp, cf)
            return out, False
        except urllib.error.HTTPError as e:
            msg = e.read().decode(errors="ignore")[:300]
            wait = 65 if e.code == 429 else min(60, 10 * (a + 1))
            msg_one_line = msg[:400].replace("\n", " ")
            print(f"  HTTP {e.code}, жду {wait}s: {msg_one_line}", flush=True)
            if e.code in (400, 403, 404):
                raise
            time.sleep(wait)
        except Exception as e:  # сеть, таймаут, кривой ответ
            print(f"  ошибка {e!r}, повтор", flush=True)
            time.sleep(min(60, 10 * (a + 1)))
    raise RuntimeError("API не ответило")


def parse_json(text):
    m = re.search(r"\{.*\}", text, re.S)
    return json.loads(m.group(0)) if m else {}


def clean(pred, payload=None):
    """Постобработка по правилам условия + привязка к исходной подстроке покупателя."""
    if pred is None:
        return "NONE"
    p = str(pred).strip()
    if not p or p.upper() == "NONE":
        return "NONE"
    p = re.sub(r"^(за|до|максимум)\s+", "", p, flags=re.I)
    p = p.rstrip("?").strip()
    # Точку в конце разметчики обычно убирают ("1,5 млн." -> "1,5 млн"), кроме сокращений
    # с точкой внутри ("т.р."): по train так в ~92% случаев.
    if p.endswith("."):
        unit = re.split(r"[\s\d]+", p)[-1]
        if unit.count(".") < 2:
            p = p[:-1].rstrip()
    if not p:
        return "NONE"
    if payload is not None:
        p = align_to_buyer(p, payload)
    return p or "NONE"


def align_to_buyer(pred, payload):
    """Восстанавливает исходные пробелы (в т.ч. неразрывный \\xa0) из текста покупателя.

    Если pred не найден у покупателя, но найден у продавца, возвращает NONE.
    """
    msgs = json.loads(payload)
    buyer_msgs = [m["text"] for m in msgs if not m["side"]]
    for t in buyer_msgs:
        if pred in t:
            return pred
    # 1. Совпадение с горизонтальными пробелами (включая \xa0) внутри одного сообщения
    parts = pred.split()
    if len(parts) > 1:
        pat = r"[ \t\xa0]+".join(re.escape(part) for part in parts)
        for t in buyer_msgs:
            m = re.search(pat, t)
            if m:
                return m.group(0)
    # 2. Совпадение без пробелов внутри одного сообщения ("500тыс" -> "500 тыс")
    compact = re.sub(r"\s+", "", pred)
    if len(compact) >= 2:
        pat = r"[ \t\xa0]*".join(re.escape(ch) for ch in compact)
        for t in buyer_msgs:
            m = re.search(pat, t)
            if m:
                return m.group(0)
    # 3. Если суммы нет у покупателя, но она есть у продавца - модель взяла цену продавца
    seller_msgs = [m["text"] for m in msgs if m["side"]]
    for t in seller_msgs:
        if pred in t:
            return "NONE"
    return pred


def make_batches(df, batch_chars):
    batch, size = [], 0
    for i, r in df.iterrows():
        t = render_chat(r.payload)
        if batch and size + len(t) > batch_chars:
            yield batch
            batch, size = [], 0
        batch.append((i, t))
        size += len(t)
    if batch:
        yield batch


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="val")
    ap.add_argument("--n", type=int, default=0, help="0 = весь сплит; иначе стратифицированная выборка")
    ap.add_argument("--model", default="gemma-4-31b-it")
    ap.add_argument("--thinking", default=None, help="minimal = без рассуждений; по умолчанию у Gemma рассуждения включены")
    ap.add_argument("--batch-chars", type=int, default=4000)
    ap.add_argument("--rpm", type=float, default=25)
    ap.add_argument("--tpm", type=float, default=15000)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    load_env()

    df = pd.read_csv(ROOT / "data" / f"{a.split}.csv", dtype=str, keep_default_na=False)
    if a.n:
        df = pd.concat([d.sample(min(len(d), a.n // 4), random_state=0)
                        for _, d in df.groupby("vertical")])
    df = df.reset_index(drop=True)

    preds, raw = {}, {}
    window = []  # (время, токены) за последнюю минуту для лимитов
    lock = threading.Lock()
    batches = list(make_batches(df, a.batch_chars))
    done = [0]
    skipped = []
    t0 = time.time()

    def work(bi_batch):
        bi, batch = bi_batch
        user = "\n\n".join(f"### CHAT {k}\n{t}" for k, (_, t) in enumerate(batch))
        est = (len(SYSTEM) + len(user)) // 2  # грубая оценка токенов для кириллицы
        if a.thinking != "minimal":
            est += 1200  # рассуждения тоже идут в минутную квоту
        while not cache_file(a.model, user, a.thinking).exists():
            with lock:
                now = time.time()
                window[:] = [(t, n) for t, n in window if now - t < 60]
                if len(window) < a.rpm and sum(n for _, n in window) + est < a.tpm:
                    window.append((now, est))  # резервируем заранее
                    break
            time.sleep(2)
        try:
            out, cached = call_api(a.model, user, a.thinking)
        except RuntimeError:
            print(f"  батч {bi} пропущен: API не ответило, перезапуск доделает из кэша", flush=True)
            with lock:
                skipped.append(bi)
            return
        try:
            ans = parse_json(out["text"])
        except Exception:
            ans = {}
            print(f"  батч {bi}: не распарсился JSON", flush=True)
        with lock:
            for k, (i, _) in enumerate(batch):
                raw[i] = ans.get(str(k))
                preds[i] = clean(raw[i], df.at[i, "payload"])
            done[0] += 1
            if done[0] % 5 == 0 or done[0] == len(batches):
                print(f"батч {done[0]}/{len(batches)}, {time.time() - t0:.0f}s", flush=True)

    with ThreadPoolExecutor(a.workers) as ex:
        list(ex.map(work, enumerate(batches)))

    if skipped:
        print(f"ВНИМАНИЕ: пропущено батчей {len(skipped)}, метрика неполная, перезапустите", flush=True)
    df["raw"] = [raw.get(i) for i in df.index]
    df["pred"] = [preds.get(i, "NONE") for i in df.index]
    out = ROOT / a.out
    out.parent.mkdir(parents=True, exist_ok=True)
    df.drop(columns=["payload"]).to_csv(out, index=False)

    if "target" in df:
        from metric import macro_f1, error_types
        macro_f1(df)
        print(error_types(df).to_string())


if __name__ == "__main__":
    main()
