import pandas as pd
from src.text_utils import extract_keywords

def build_narrative_summary(df):
    rows = []
    group_cols = ["narrative_id", "narrative_name", "narrative_category", "narrative_risk_level"]
    for keys, cluster in df.groupby(group_cols, dropna=False):
        nid, name, cat, risk = keys
        rows.append({"narrative_id": nid, "narrative_name": name, "category": cat, "risk_level": risk,
                     "message_count": int(len(cluster)),
                     "avg_narrative_score": round(float(cluster["narrative_score"].mean()), 3),
                     "avg_risk_score": round(float(cluster["risk_score"].mean()), 3),
                     "keywords": extract_keywords(cluster["analysis_text"].astype(str).tolist(), 12)})
    out = pd.DataFrame(rows)
    return out.sort_values(["message_count", "avg_narrative_score"], ascending=[False, False]).reset_index(drop=True) if not out.empty else out
