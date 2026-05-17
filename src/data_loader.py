from pathlib import Path
import pandas as pd

def load_input_data(path=None, direct_text=None, text_column="text"):
    if direct_text:
        return pd.DataFrame([{"doc_id":1,"id":1,"title":"Ручний ввід","text":direct_text,"source":"manual_input","date":""}])
    fp = Path(path)
    if not fp.exists():
        raise FileNotFoundError(f"Файл не знайдено: {fp}")
    if fp.suffix.lower() == ".txt":
        return pd.DataFrame([{"doc_id":1,"id":1,"title":fp.stem,"text":fp.read_text(encoding="utf-8"),"source":str(fp),"date":""}])
    if fp.suffix.lower() == ".csv":
        df = pd.read_csv(fp, encoding="utf-8")
    elif fp.suffix.lower() in [".xlsx",".xls"]:
        df = pd.read_excel(fp)
    elif fp.suffix.lower() == ".json":
        df = pd.read_json(fp)
    else:
        raise ValueError("Підтримуються CSV, XLSX, JSON або TXT.")
    if text_column != "text" and text_column in df.columns:
        df = df.rename(columns={text_column:"text"})
    if "doc_id" not in df.columns:
        df.insert(0, "doc_id", range(1, len(df)+1))
    if "id" not in df.columns:
        df.insert(1, "id", range(1, len(df)+1))
    for c, v in {"title":"", "source":str(fp), "date":""}.items():
        if c not in df.columns:
            df[c] = v
    return df

def validate_dataset(df, text_column="text"):
    if text_column not in df.columns:
        raise ValueError(f"Немає колонки {text_column}")
    if df.empty or df[text_column].dropna().astype(str).str.strip().eq("").all():
        raise ValueError("Набір даних порожній або без тексту.")
