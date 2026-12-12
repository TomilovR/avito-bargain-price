"""Метрика Авито: F1 по точному совпадению текста цены отдельно по вертикалям, затем среднее."""
import pandas as pd

VERTICALS = ["Goods", "Transport", "Realty", "Services"]


def f1_counts(gold, pred):
    p = t = c = 0
    for g, y in zip(gold, pred):
        if y != "NONE":
            p += 1
        if g != "NONE":
            t += 1
        if g != "NONE" and y == g:
            c += 1
    return p, t, c, (2 * c / (p + t) if p + t else 1.0)


def macro_f1(df, gold_col="target", pred_col="pred", verbose=True):
    """df: колонки vertical, target, pred. Возвращает макро-F1 и таблицу по вертикалям."""
    rows = []
    for v in VERTICALS:
        d = df[df.vertical == v]
        if not len(d):
            continue
        p, t, c, f1 = f1_counts(d[gold_col], d[pred_col])
        rows.append(dict(vertical=v, n=len(d), P=p, T=t, C=c, F1=round(f1, 4)))
    tab = pd.DataFrame(rows)
    score = tab.F1.mean()
    if verbose:
        print(tab.to_string(index=False))
        print(f"macro-F1 = {score:.4f}")
    return score, tab


def error_types(df, gold_col="target", pred_col="pred"):
    """Разбивка ошибок: лишняя цена, пропуск, неверная цена."""
    g, y = df[gold_col], df[pred_col]
    return pd.Series({
        "ok": ((g == y)).sum(),
        "extra (gold NONE)": ((g == "NONE") & (y != "NONE")).sum(),
        "miss (pred NONE)": ((g != "NONE") & (y == "NONE")).sum(),
        "wrong price": ((g != "NONE") & (y != "NONE") & (g != y)).sum(),
    })
