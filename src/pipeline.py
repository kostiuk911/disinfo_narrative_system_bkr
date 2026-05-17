from pathlib import Path

from src.config import AppConfig
from src.data_loader import load_input_data, validate_dataset
from src.article_chunker import chunk_dataframe
from src.preprocessing import preprocess_dataframe
from src.ml_classifier import MLDisinformationClassifier
from src.narrative_database import NarrativeDatabase
from src.narrative_matcher import NarrativeMatcher
from src.ml_clustering import MLNarrativeClusterer
from src.topic_modeling import build_narrative_summary
from src.storage import save_results_to_csv, save_results_to_sqlite
from src.visualization import build_all_plots
from src.reporting import build_html_report


def run_analysis(
    input_path=None,
    direct_text=None,
    text_column="text",
    force_train=False,
    clusters=None,
    results_dir=None,
    reports_dir=None,
    sqlite_path=None,
    train_path=None,
):
    cfg = AppConfig()

    results_dir = results_dir or cfg.results_dir
    reports_dir = reports_dir or cfg.reports_dir
    sqlite_path = sqlite_path or cfg.sqlite_path
    train_path = train_path or cfg.default_train_path

    df = load_input_data(path=input_path, direct_text=direct_text, text_column=text_column)
    validate_dataset(df, text_column="text")

    df = chunk_dataframe(df, text_column="text", max_chars=cfg.max_chunk_chars, min_chars=cfg.min_chunk_chars)
    df = preprocess_dataframe(df, text_column="chunk_text")

    classifier = MLDisinformationClassifier(cfg.classifier_model_path, train_path).load_or_train(force_train=force_train)
    df = classifier.predict_dataframe(df, text_column="analysis_text")

    narrative_db = NarrativeDatabase(cfg.narrative_db_path)
    matcher = NarrativeMatcher(narrative_db.all(), cfg.min_match_score)
    df, top_matches = matcher.predict_dataframe(df, text_column="cleaned_text")

    clusterer = MLNarrativeClusterer(clusters)
    df, cluster_summary = clusterer.fit_predict(df, text_column="analysis_text")

    narrative_summary = build_narrative_summary(df)

    Path(results_dir).mkdir(parents=True, exist_ok=True)
    Path(reports_dir).mkdir(parents=True, exist_ok=True)

    save_results_to_csv(df, narrative_summary, cluster_summary, top_matches, results_dir)
    save_results_to_sqlite(df, narrative_summary, cluster_summary, top_matches, sqlite_path)
    build_all_plots(df, cluster_summary, results_dir)
    build_html_report(df, narrative_summary, cluster_summary, top_matches, results_dir, reports_dir, classifier.metrics)

    disinfo_count = int((df["ml_label"] == "disinfo").sum()) if "ml_label" in df.columns else 0
    credible_count = int((df["ml_label"] == "credible").sum()) if "ml_label" in df.columns else 0
    top_narrative = "—"
    if not narrative_summary.empty:
        top_narrative = str(narrative_summary.iloc[0]["narrative_name"])

    summary = {
        "total_fragments": int(len(df)),
        "disinfo_fragments": disinfo_count,
        "credible_fragments": credible_count,
        "avg_risk_score": round(float(df["risk_score"].mean()), 3) if "risk_score" in df.columns and len(df) else 0.0,
        "top_narrative": top_narrative,
        "narrative_count": int(df["narrative_name"].nunique()) if "narrative_name" in df.columns else 0,
        "cluster_count": int(df["ml_cluster_id"].nunique()) if "ml_cluster_id" in df.columns else 0,
        "ml_metrics": classifier.metrics,
    }

    return {
        "messages": df,
        "narrative_summary": narrative_summary,
        "cluster_summary": cluster_summary,
        "top_matches": top_matches,
        "summary": summary,
        "results_dir": results_dir,
        "reports_dir": reports_dir,
        "sqlite_path": sqlite_path,
    }
