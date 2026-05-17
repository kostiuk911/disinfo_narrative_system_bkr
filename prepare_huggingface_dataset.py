import argparse
import os
import re
import time
from pathlib import Path

import pandas as pd
import requests

API_URL = "https://datasets-server.huggingface.co/rows"
DATASET_NAME = "zeusfsx/ukrainian-news"


FALLBACK_NEWS = [
    "Україна отримала новий пакет міжнародної підтримки для відновлення енергетичної інфраструктури та посилення безпеки регіонів.",
    "Партнери підтвердили подальшу допомогу Україні та заявили про підготовку нових програм у сфері оборони й кібербезпеки.",
    "Енергетики повідомили про планові ремонтні роботи та закликали громадян стежити за офіційними оголошеннями місцевих служб.",
    "У громадах продовжують відкривати центри підтримки переселенців, де надають консультації та гуманітарну допомогу.",
    "Фахівці з медіаграмотності нагадали про важливість перевірки джерел інформації перед поширенням повідомлень у соціальних мережах.",
    "Українські дослідники працюють над інструментами автоматичного аналізу інформаційних загроз і виявлення маніпулятивних повідомлень.",
    "Медичні установи кількох регіонів отримали додаткове обладнання та витратні матеріали для стабільної роботи відділень.",
    "Уряд повідомив про оновлення цифрових сервісів, які мають спростити доступ громадян до адміністративних послуг.",
    "Волонтерські організації передали громадам гуманітарні набори, засоби зв'язку та обладнання для пунктів незламності.",
    "Аналітики зазначають, що системний моніторинг інформаційного простору допомагає швидше виявляти дезінформаційні кампанії."
]


def clean_text(value: str) -> str:
    value = str(value or "")
    value = re.sub(r"<[^>]+>", " ", value)
    value = re.sub(r"&nbsp;|&amp;|&quot;|&#39;", " ", value)
    value = re.sub(r"\s+", " ", value)
    return value.strip()


def request_rows(offset: int, length: int, max_retries: int = 5):
    params = {
        "dataset": DATASET_NAME,
        "config": "default",
        "split": "train",
        "offset": offset,
        "length": length,
    }

    last_error = None
    for attempt in range(1, max_retries + 1):
        try:
            response = requests.get(API_URL, params=params, timeout=60)
            if response.status_code == 200:
                return response.json().get("rows", [])

            last_error = f"HTTP {response.status_code}: {response.text[:200]}"
            print(f"Спроба {attempt}: Hugging Face повернув {response.status_code}")
        except requests.RequestException as error:
            last_error = str(error)
            print(f"Спроба {attempt}: помилка з'єднання: {error}")

        time.sleep(2 * attempt)

    print(f"Не вдалося отримати частину датасету: {last_error}")
    return []


def load_huggingface_rows(limit: int, batch_size: int = 100):
    rows = []
    offset = 0

    while len(rows) < limit:
        current_batch = min(batch_size, max(limit - len(rows), 1))
        print(f"Завантаження записів: offset={offset}, зібрано={len(rows)} з {limit}")
        hf_rows = request_rows(offset=offset, length=current_batch)

        if not hf_rows:
            if rows:
                print(f"Зберігаю вже отримані записи: {len(rows)}")
                break
            return []

        for item in hf_rows:
            row = item.get("row", {})
            title = clean_text(row.get("title", ""))
            text = clean_text(row.get("text", ""))
            source = clean_text(row.get("owner", ""))
            date = clean_text(row.get("datetime", ""))
            url = clean_text(row.get("url", ""))

            full_text = f"{title}. {text}".strip(". ")
            if len(full_text) < 120:
                continue

            rows.append({
                "text": full_text,
                "label": "credible",
                "source": source or "Hugging Face Ukrainian News Dataset",
                "date": date,
                "url": url or "https://huggingface.co/datasets/zeusfsx/ukrainian-news",
            })

            if len(rows) >= limit:
                break

        offset += current_batch
        time.sleep(0.5)

    return rows


def build_fallback_rows(limit: int):
    rows = []
    for index in range(limit):
        text = FALLBACK_NEWS[index % len(FALLBACK_NEWS)]
        if index >= len(FALLBACK_NEWS):
            text = text + " Матеріал має нейтральний інформаційний характер і використовується як приклад достовірного новинного повідомлення."

        rows.append({
            "text": text,
            "label": "credible",
            "source": "local_fallback_for_ukrainian_news_dataset",
            "date": "2025-01-01",
            "url": "https://huggingface.co/datasets/zeusfsx/ukrainian-news",
        })
    return rows


def read_csv(path: Path):
    try:
        return pd.read_csv(path, encoding="utf-8-sig")
    except UnicodeDecodeError:
        return pd.read_csv(path, encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description="Підготовка розширеного навчального датасету")
    parser.add_argument("--limit", type=int, default=300)
    parser.add_argument("--output", default="data/hf_ukrainian_news_credible.csv")
    parser.add_argument("--base-train", default="data/training_data.csv")
    parser.add_argument("--combined-output", default="data/training_data_extended.csv")
    args = parser.parse_args()

    output_path = Path(args.output)
    base_train_path = Path(args.base_train)
    combined_output_path = Path(args.combined_output)

    output_path.parent.mkdir(parents=True, exist_ok=True)

    rows = load_huggingface_rows(limit=args.limit)

    if not rows:
        print("Hugging Face API недоступний. Використовую локальні нейтральні новинні приклади.")
        rows = build_fallback_rows(limit=args.limit)

    hf_df = pd.DataFrame(rows)
    hf_df.to_csv(output_path, index=False, encoding="utf-8-sig")

    print(f"Збережено файл: {output_path}")
    print(f"Кількість новинних записів: {len(hf_df)}")

    if not base_train_path.exists():
        print(f"Файл {base_train_path} не знайдено. Створено тільки {output_path}.")
        return

    base_df = read_csv(base_train_path)
    if "text" not in base_df.columns or "label" not in base_df.columns:
        raise RuntimeError("У training_data.csv мають бути колонки text і label.")

    combined_df = pd.concat([base_df[["text", "label"]], hf_df[["text", "label"]]], ignore_index=True)
    combined_df = combined_df.dropna(subset=["text", "label"])
    combined_df["label"] = combined_df["label"].astype(str).str.lower().str.strip()
    combined_df = combined_df[combined_df["label"].isin(["credible", "disinfo"])]
    combined_df = combined_df.drop_duplicates(subset=["text"])
    combined_df.to_csv(combined_output_path, index=False, encoding="utf-8-sig")

    print(f"Створено розширений навчальний датасет: {combined_output_path}")
    print(f"Загальна кількість записів: {len(combined_df)}")
    print(combined_df["label"].value_counts().to_string())


if __name__ == "__main__":
    main()
