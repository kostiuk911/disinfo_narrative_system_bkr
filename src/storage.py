from pathlib import Path
import sqlite3

def save_results_to_csv(df, narrative_summary, cluster_summary, top_matches, results_dir):
    path = Path(results_dir)
    path.mkdir(parents=True, exist_ok=True)
    cols = ["doc_id","id","chunk_id","title","source","date","chunk_text","cleaned_text","analysis_text","ml_label",
            "predicted_class","confidence","risk_score","ml_cluster_id","narrative_name","narrative_category",
            "narrative_risk_level","narrative_score","matched_keywords","matched_phrases","narrative_description"]
    df[[c for c in cols if c in df.columns]].to_csv(path/"classification_results.csv", index=False, encoding="utf-8-sig")
    df.to_csv(path/"message_chunks.csv", index=False, encoding="utf-8-sig")
    narrative_summary.to_csv(path/"narratives.csv", index=False, encoding="utf-8-sig")
    cluster_summary.to_csv(path/"ml_clusters.csv", index=False, encoding="utf-8-sig")
    top_matches.to_csv(path/"top_matches.csv", index=False, encoding="utf-8-sig")

def save_results_to_sqlite(df, narrative_summary, cluster_summary, top_matches, sqlite_path):
    path = Path(sqlite_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(path) as conn:
        df.to_sql("messages", conn, if_exists="replace", index=False)
        narrative_summary.to_sql("narratives", conn, if_exists="replace", index=False)
        cluster_summary.to_sql("ml_clusters", conn, if_exists="replace", index=False)
        top_matches.to_sql("top_matches", conn, if_exists="replace", index=False)
