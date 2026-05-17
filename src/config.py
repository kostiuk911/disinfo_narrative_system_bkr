from dataclasses import dataclass

@dataclass
class AppConfig:
    results_dir: str = "results"
    reports_dir: str = "reports"
    sqlite_path: str = "results/analysis_results.sqlite"
    narrative_db_path: str = "knowledge_base/narratives_uk.json"
    classifier_model_path: str = "models/disinfo_classifier.joblib"
    default_train_path: str = "data/training_data_extended.csv"
    max_chunk_chars: int = 900
    min_chunk_chars: int = 120
    min_match_score: float = 0.12
