import argparse
from pathlib import Path

from src.config import AppConfig
from src.pipeline import run_analysis


def parse_args():
    p = argparse.ArgumentParser(description="Система виявлення дезінформації та формування наративів")
    p.add_argument("--input", default="data/sample_data_30.csv")
    p.add_argument("--text-column", default="text")
    p.add_argument("--text", default=None)
    p.add_argument("--train-data", default=None)
    p.add_argument("--force-train", action="store_true")
    p.add_argument("--clusters", type=int, default=None)
    return p.parse_args()


def main():
    args = parse_args()
    cfg = AppConfig()

    print("1. Завантаження і аналіз даних...")
    result = run_analysis(
        input_path=args.input,
        direct_text=args.text,
        text_column=args.text_column,
        force_train=args.force_train,
        clusters=args.clusters,
        train_path=args.train_data or cfg.default_train_path,
    )

    print("\nГотово. Основні результати:")
    print(f"- {Path(result['results_dir']) / 'classification_results.csv'}")
    print(f"- {Path(result['results_dir']) / 'message_chunks.csv'}")
    print(f"- {Path(result['results_dir']) / 'narratives.csv'}")
    print(f"- {Path(result['results_dir']) / 'ml_clusters.csv'}")
    print(f"- {Path(result['results_dir']) / 'top_matches.csv'}")
    print(f"- {result['sqlite_path']}")
    print(f"- {Path(result['reports_dir']) / 'report.html'}")


if __name__ == "__main__":
    main()
