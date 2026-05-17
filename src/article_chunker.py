import re
import pandas as pd

def split_text_into_chunks(text, max_chars=900, min_chars=120):
    text = str(text).strip()
    parts = [p.strip() for p in re.split(r"\n\s*\n+", text) if p.strip()]
    if len(parts) <= 1:
        parts = [p.strip() for p in re.split(r"(?<=[.!?])\s+", text) if p.strip()]
    chunks, cur = [], ""
    for part in parts:
        sentences = [part] if len(part) <= max_chars else [s.strip() for s in re.split(r"(?<=[.!?])\s+", part) if s.strip()]
        for s in sentences:
            if not cur:
                cur = s
            elif len(cur) + len(s) + 1 <= max_chars:
                cur += " " + s
            else:
                if len(cur) >= min_chars:
                    chunks.append(cur.strip())
                cur = s
    if cur.strip():
        if chunks and len(cur) < min_chars:
            chunks[-1] = chunks[-1] + " " + cur.strip()
        else:
            chunks.append(cur.strip())
    return chunks

def chunk_dataframe(df, text_column="text", max_chars=900, min_chars=120):
    rows = []
    for _, row in df.iterrows():
        for i, chunk in enumerate(split_text_into_chunks(row[text_column], max_chars, min_chars), 1):
            r = row.to_dict()
            r["chunk_id"] = i
            r["chunk_text"] = chunk
            rows.append(r)
    if not rows:
        raise ValueError("Після поділу не залишилось тексту.")
    return pd.DataFrame(rows).reset_index(drop=True)
