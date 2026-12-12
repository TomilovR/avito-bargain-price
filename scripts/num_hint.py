"""Парсер числовых выражений покупателя для подсказки порядка величин в шапке чата.

Вытаскивает числа из реплик покупателя (включая сокращения к/тыс/млн/лям, "тысяч 5" и
словесные числительные), отбрасывает телефоны/даты/размеры и собирает короткую строку
в шапку чата вне buyer_spans.
"""
import json
import re
from typing import List, Optional, Tuple

# Явный мусор, который заменяем пробелами той же длины до поиска чисел
_NOISE_PATTERNS = [
    re.compile(r"https?://\S+"),
    # Телефоны: +7 / 8 (9xx) xxx-xx-xx или 10-11 цифр подряд
    re.compile(r"(?<!\d)(?:\+7|8)[\s\-\(\)]*\d{3}[\s\-\(\)]*\d{3}[\s\-]*\d{2}[\s\-]*\d{2}(?!\d)"),
    re.compile(r"(?<!\d)\d{10,}(?!\d)"),
    # Даты и время
    re.compile(r"(?<!\d)\d{1,2}\.\d{1,2}\.\d{2,4}(?!\d)"),
    re.compile(r"(?<!\d)\d{1,2}:\d{2}(?::\d{2})?(?!\d)"),
]

# Неценовые единицы измерения сразу после числа (или после диапазона "1,5-1,6см")
_NON_PRICE_UNITS = (
    r"(?:см|мм|м2|м²|кв\.?\s*м|кв\.?|кг|гр\.?|гб|gb|тб|tb|мб|mb|л\.?\s*с\.?|лс|"
    r"км|км/ч|год\w*|лет|г\.?\s*в\.?|мес\w*|дн\w*|час\w*|мин\w*|сек\w*|шт\.?|"
    r"сот\w*|эт\.?|этаж\w*|комн\w*|дюйм\w*|%|проц\w*|литр\w*|объем\w*|куб\w*)"
)
_NON_PRICE_UNIT_RE = re.compile(
    rf"^(?:[ \t\u00a0]*[-–—][ \t\u00a0]*\d+(?:[.,]\d+)?)?[ \t\u00a0]*{_NON_PRICE_UNITS}(?![а-яёa-z0-9])",
    re.IGNORECASE,
)

# Единицы-множители и валюта сразу после числа (только в пределах одной строки, без \n)
_UNIT_RE = re.compile(
    r"^(?:[ \t\u00a0,]*)"
    r"(?:"
    r"(?P<mln>млн\.?|миллион\w*|мильон\w*|лям\w*|кк|kk)"
    r"|(?P<ths>тыс(?:яч\w*)?\.?|тыщ\w*|т\.?[ \t\u00a0]*р\.?|тр|к|k|т(?![а-яёa-z0-9]))"
    r"|(?P<rub>₽|руб(?:л\w*)?\.?|р\.?(?![а-яёa-z0-9]))"
    r")(?![а-яёa-z0-9])",
    re.IGNORECASE,
)

# Префиксный множитель перед числом: "тысяч 5", "тыс 50", "млн 2", "ляма 1,5" (без переноса строки)
_PREFIX_MULT_RE = re.compile(
    r"(?<![а-яёa-z0-9])"
    r"(?:"
    r"(?P<mln>млн\.?|миллион\w*|мильон\w*|лям\w*)"
    r"|(?P<ths>тысяч\w*|тыс\.?|тыщ\w*)"
    r")"
    r"[ \t\u00a0]+$",
    re.IGNORECASE,
)

# Цифровые числа: с разделителями тысяч (1 500 000, 300.000), дробные (1.5, 3,8) или целые (380)
_DIGIT_NUM_RE = re.compile(
    r"(?<![а-яёa-z0-9])"
    r"(?:"
    r"\d{1,3}(?:[ \t\u00a0.,]\d{3})+"
    r"|\d+[.,]\d{1,2}"
    r"|\d+"
    r")"
    r"(?!\d)",
    re.IGNORECASE,
)

# Словарь русских числительных
_WORD_NUMS = {
    "один": 1, "одна": 1, "одну": 1, "одного": 1,
    "два": 2, "две": 2, "двух": 2, "пару": 2,
    "три": 3, "трех": 3, "трёх": 3,
    "четыре": 4, "четырех": 4, "четырёх": 4,
    "пять": 5, "пяти": 5,
    "шесть": 6, "шести": 6,
    "семь": 7, "семи": 7,
    "восемь": 8, "восьми": 8,
    "девять": 9, "девяти": 9,
    "десять": 10, "десяти": 10, "десятка": 10, "десятку": 10,
    "одиннадцать": 11, "двенадцать": 12, "тринадцать": 13, "четырнадцать": 14,
    "пятнадцать": 15, "шестнадцать": 16, "семнадцать": 17, "восемнадцать": 18, "девятнадцать": 19,
    "двадцать": 20, "тридцать": 30, "сорок": 40,
    "пятьдесят": 50, "писят": 50, "пятьсят": 50, "полтинник": 50, "полтос": 50,
    "шестьдесят": 60, "семьдесят": 70, "восемьдесят": 80, "девяносто": 90,
    "сто": 100, "сотка": 100, "сотку": 100, "сотки": 100, "сотни": 100,
    "двести": 200, "триста": 300, "трехсот": 300, "трёхсот": 300,
    "четыреста": 400, "пятьсот": 500, "пятисот": 500,
    "шестьсот": 600, "семьсот": 700, "восемьсот": 800, "девятьсот": 900,
    "полтора": 1.5, "полторы": 1.5,
}

# Множители после числительного; отдельно без числа допустимы только _STANDALONE_MULTS (ед. число)
_WORD_MULTS = {
    "тысяча": 1_000, "тысячу": 1_000, "тысячи": 1_000, "тысяч": 1_000,
    "тыс": 1_000, "тыщ": 1_000, "тыщи": 1_000, "тыщу": 1_000,
    "миллион": 1_000_000, "миллиона": 1_000_000, "миллионов": 1_000_000,
    "мильон": 1_000_000, "мильона": 1_000_000, "млн": 1_000_000,
    "лям": 1_000_000, "ляма": 1_000_000, "лямов": 1_000_000, "лямон": 1_000_000,
}

_STANDALONE_MULTS = {"тысяча", "тысячу", "тыщу", "миллион", "мильон", "лям", "лямон"}

_SPECIAL_WORD_PHRASES = [
    (re.compile(r"(?<![а-яёa-z])(?:пол[ \t\u00a0]*миллиона|полмиллиона|пол[ \t\u00a0]*ляма|полляма)(?![а-яёa-z])", re.IGNORECASE), 500_000.0, True),
    (re.compile(r"(?<![а-яёa-z])(?:полтора[ \t\u00a0]*(?:миллиона|ляма|млн)|полторашка)(?![а-яёa-z])", re.IGNORECASE), 1_500_000.0, True),
]

_WORD_TOKEN_RE = re.compile(r"[а-яё]+", re.IGNORECASE)


def _strip_noise(text: str) -> str:
    s = text
    for pat in _NOISE_PATTERNS:
        s = pat.sub(lambda m: " " * len(m.group(0)), s)
    return s


def _parse_digit_value(raw_num: str) -> Optional[float]:
    if re.fullmatch(r"\d{1,3}(?:[\s\u00a0.,]\d{3})+", raw_num):
        digits = re.sub(r"[\s\u00a0.,]", "", raw_num)
        return float(digits)
    if re.fullmatch(r"\d+[.,]\d{1,2}", raw_num):
        return float(raw_num.replace(",", "."))
    if raw_num.isdigit():
        return float(raw_num)
    return None


def extract_numbers_from_text(text: str) -> List[Tuple[str, float, bool]]:
    """Возвращает [(raw_span, raw_value, has_explicit_mult_or_currency), ...] из одного текста."""
    clean = _strip_noise(text)
    found: List[Tuple[int, int, str, float, bool]] = []

    # 1. Цифровые числа (с проверкой префиксного множителя слева и суффиксного справа)
    for m in _DIGIT_NUM_RE.finditer(clean):
        s, e = m.start(), m.end()
        raw_num = text[s:e]
        val = _parse_digit_value(raw_num)
        if val is None or val <= 0:
            continue
        tail = clean[e:]
        if _NON_PRICE_UNIT_RE.match(tail):
            continue

        mult = 1.0
        has_explicit = False
        start_pos = s
        end_pos = e

        um = _UNIT_RE.match(tail)
        if um:
            if um.group("mln"):
                mult = 1_000_000.0
                has_explicit = True
                end_pos = e + um.end()
            elif um.group("ths"):
                mult = 1_000.0
                has_explicit = True
                end_pos = e + um.end()
            elif um.group("rub"):
                mult = 1.0
                has_explicit = True
                end_pos = e + um.end()
        elif tail and tail[0].isalpha():
            continue

        # Если справа множителя нет, проверяем префикс слева ("тысяч 5", "тыс 50", "млн 2")
        if mult == 1.0:
            head = clean[max(0, s - 20):s]
            pm = _PREFIX_MULT_RE.search(head)
            if pm:
                if pm.group("mln"):
                    mult = 1_000_000.0
                elif pm.group("ths"):
                    mult = 1_000.0
                has_explicit = True
                start_pos = max(0, s - 20) + pm.start()

        span_txt = text[start_pos:end_pos].strip()
        if not has_explicit and "." not in raw_num and "," not in raw_num and val < 5:
            continue
        found.append((start_pos, end_pos, span_txt, val * mult, has_explicit))

    # 2. Спец-словесные фразы
    used_ranges = [(s, e) for s, e, _, _, _ in found]

    def overlaps(a: int, b: int) -> bool:
        return any(not (b <= us or a >= ue) for us, ue in used_ranges)

    for pat, sval, hexp in _SPECIAL_WORD_PHRASES:
        for m in pat.finditer(clean):
            if not overlaps(m.start(), m.end()):
                found.append((m.start(), m.end(), text[m.start():m.end()].strip(), sval, hexp))
                used_ranges.append((m.start(), m.end()))

    # 3. Последовательности русских числительных (например "триста сорок тысяч", "миллион", "сотку")
    tokens = [(m.start(), m.end(), m.group(0).lower()) for m in _WORD_TOKEN_RE.finditer(clean)]
    i = 0
    while i < len(tokens):
        ts, te, w = tokens[i]
        if overlaps(ts, te):
            i += 1
            continue
        # Голый множитель без числительного допускаем только в ед. числе (миллион/лям/тысячу)
        if w in _WORD_NUMS or w in _STANDALONE_MULTS:
            j = i
            total = 0.0
            cur = 0.0
            has_mult = False
            has_num_word = False
            while j < len(tokens):
                ws, we, wj = tokens[j]
                if j > i:
                    gap = clean[tokens[j - 1][1]:ws]
                    if not re.fullmatch(r"[ \t\u00a0\-]+", gap):
                        break
                if overlaps(ws, we):
                    break
                if wj in _WORD_NUMS:
                    cur += _WORD_NUMS[wj]
                    has_num_word = True
                    j += 1
                elif wj in _WORD_MULTS:
                    mval = _WORD_MULTS[wj]
                    if cur == 0.0:
                        if wj not in _STANDALONE_MULTS:
                            break
                        cur = 1.0
                    total += cur * mval
                    cur = 0.0
                    has_mult = True
                    j += 1
                else:
                    break
            val = total + cur
            end_pos = tokens[j - 1][1]
            tail = clean[end_pos:]
            has_rub = False
            um = _UNIT_RE.match(tail)
            if um and um.group("rub"):
                has_rub = True
                end_pos = end_pos + um.end()
            if val > 0 and (has_mult or has_rub or (has_num_word and val >= 50)):
                span_txt = text[ts:end_pos].strip()
                found.append((ts, end_pos, span_txt, val, has_mult or has_rub))
                used_ranges.append((ts, end_pos))
            i = max(j, i + 1)
        else:
            i += 1

    found.sort(key=lambda x: x[0])
    return [(sp, v, he) for _, _, sp, v, he in found]


def _harmonize_scales(
    buyer_nums: List[Tuple[str, float, bool]],
    all_nums: List[Tuple[str, float, bool]],
) -> List[Tuple[str, float]]:
    """Согласует масштаб голых сокращённых чисел с якорными суммами чата без переворотов порядка."""
    if not buyer_nums:
        return []

    anchors = [v for _, v, he in all_nums if (he and v >= 2_000) or v >= 10_000]
    if not anchors:
        return [(sp, v) for sp, v, _ in buyer_nums]

    max_a = max(anchors)

    out = []
    for sp, v, he in buyer_nums:
        nv = v
        if not he:
            is_decimal = ("." in sp or "," in sp) and not re.fullmatch(r"\d{1,3}(?:[.,]\d{3})+", sp)
            if is_decimal and v < 50 and max_a >= 500_000:
                # Дробное число вроде "1.5", "3,8" в чате про миллионы -> млн
                nv = v * 1_000_000.0
            elif is_decimal and v < 20 and max_a >= 2_000:
                # Дробное число вроде "2,5" в чате про тысячи ("2500") -> тыс
                nv = v * 1_000.0
            elif (not is_decimal) and 20 <= v < 1000 and max_a >= 25_000:
                # Голое дву-/трёхзначное число (20..999) в чате с якорной суммой >= 25к -> тыс
                nv = v * 1_000.0
        out.append((sp, nv))
    return out


def build_num_hint(payload: str, max_items: int = 8) -> str:
    """Формирует нейтральную компактную строку порядка чисел покупателя для шапки чата.

    Пример: "Порядок чисел П: 70 т.р < 75 т.р < 80 т.р"
    Возвращает пустую строку, если у покупателя меньше 2 разных по величине чисел.
    """
    msgs = json.loads(payload)
    buyer_nums: List[Tuple[str, float, bool]] = []
    all_nums: List[Tuple[str, float, bool]] = []

    for m in msgs:
        txt = m["text"]
        if not txt or txt.strip() == "<IMAGE>":
            continue
        nums = extract_numbers_from_text(txt)
        all_nums.extend(nums)
        if not m["side"]:
            buyer_nums.extend(nums)

    if len(buyer_nums) < 2:
        return ""

    normed = _harmonize_scales(buyer_nums, all_nums)

    groups = {}
    for sp, val in normed:
        key = round(val, 2)
        if key not in groups:
            groups[key] = []
        if sp not in groups[key]:
            groups[key].append(sp)

    if len(groups) < 2:
        return ""

    sorted_keys = sorted(groups.keys())
    if len(sorted_keys) > max_items:
        sorted_keys = sorted_keys[-max_items:]

    parts = [" = ".join(groups[k][:2]) for k in sorted_keys]
    return "Порядок чисел П: " + " < ".join(parts)
