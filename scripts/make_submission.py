"""Сборка и строгая валидация answer.csv по требованиям Stepik.

Использование:
    python scripts/make_submission.py runs/test_g31_min.csv answer.csv
"""
import csv
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent


def main():
    if len(sys.argv) < 3:
        print("Использование: python scripts/make_submission.py <preds.csv> <answer.csv>")
        sys.exit(1)

    pred_path = Path(sys.argv[1])
    if not pred_path.is_absolute():
        pred_path = ROOT / pred_path
    out_path = Path(sys.argv[2])
    if not out_path.is_absolute():
        out_path = ROOT / out_path

    test_df = pd.read_csv(ROOT / "data" / "test.csv", dtype=str, keep_default_na=False)
    pred_df = pd.read_csv(pred_path, dtype=str, keep_default_na=False)

    assert len(pred_df) == len(test_df), f"Число строк не совпадает: {len(pred_df)} != {len(test_df)}"
    assert set(pred_df["chat_id"]) == set(test_df["chat_id"]), "Набор chat_id не совпадает с test.csv"
    assert pred_df["chat_id"].nunique() == len(test_df), "Есть дубликаты chat_id"

    sub = pd.DataFrame({
        "chat_id": pred_df["chat_id"].astype(str),
        "target_price": pred_df["pred"].astype(str).str.strip(),
    })

    # Проверка на пустые поля и переносы строк
    # "NONE" заглавными допустимо, "none" в нижнем регистре приводим к "NONE"
    sub.loc[sub["target_price"].str.upper() == "NONE", "target_price"] = "NONE"
    bad_empty = (sub["target_price"] == "") | (sub["target_price"].str.lower() == "nan")
    assert not bad_empty.any(), f"Найдены пустые/NaN значения: {bad_empty.sum()}"
    assert not sub["target_price"].str.contains(r"[\r\n]").any(), "Найдены переносы строк внутри target_price"

    sub.to_csv(out_path, index=False, encoding="utf-8", quoting=csv.QUOTE_MINIMAL)

    # Повторное чтение через стандартный csv.reader для проверки формата
    with open(out_path, encoding="utf-8", newline="") as f:
        rows = list(csv.reader(f))
    assert rows[0] == ["chat_id", "target_price"], f"Неверный заголовок: {rows[0]}"
    assert len(rows) == len(test_df) + 1, f"Неверное число строк в CSV: {len(rows)}"
    assert all(len(r) == 2 and r[0] != "" and r[1] != "" for r in rows[1:]), "Есть битые строки в CSV"

    # Статистика по вертикалям
    merged = test_df[["chat_id", "vertical"]].merge(sub, on="chat_id")
    merged["has_price"] = merged["target_price"] != "NONE"
    print(f"OK: {out_path} ({len(sub)} строк, UTF-8, формат проверен)")
    print(merged.groupby("vertical")["has_price"].agg(["count", "sum", "mean"]).round(3))
    print("Примеры с запятой:", sub[sub["target_price"].str.contains(",")].head(5).values.tolist())


if __name__ == "__main__":
    main()
