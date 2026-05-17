from pathlib import Path
from collections import Counter
from src.text_utils import tokenize_uk

def build_all_plots(df, cluster_summary, results_dir):
    import matplotlib.pyplot as plt
    path = Path(results_dir)
    path.mkdir(parents=True, exist_ok=True)

    def bar(counts, title, xlabel, ylabel, filename, horizontal=False):
        plt.figure(figsize=(11,6))
        if horizontal:
            counts.sort_values().plot(kind="barh")
        else:
            plt.bar(counts.index.astype(str), counts.values)
            plt.xticks(rotation=0, ha="center")
        plt.title(title)
        plt.xlabel(xlabel)
        plt.ylabel(ylabel)
        plt.tight_layout()
        plt.savefig(path/filename, dpi=220)
        plt.close()

    bar(df["predicted_class"].value_counts(), "Розподіл повідомлень за класами", "Клас", "Кількість", "class_distribution.png")
    bar(df["narrative_name"].value_counts().head(12), "Найчастіше виявлені наративи", "Кількість", "Наратив", "narrative_distribution.png", True)
    bar(df["narrative_category"].value_counts().head(12), "Розподіл за категоріями", "Кількість", "Категорія", "category_distribution.png", True)
    bar(df["ml_cluster_id"].astype(str).value_counts().sort_index(), "Розподіл за ML-кластерами", "ML-кластер", "Кількість", "ml_cluster_distribution.png")

    plt.figure(figsize=(9,5))
    plt.hist(df["confidence"], bins=8)
    plt.title("Розподіл впевненості ML-класифікації")
    plt.xlabel("Впевненість")
    plt.ylabel("Кількість")
    plt.tight_layout()
    plt.savefig(path/"confidence_distribution.png", dpi=220)
    plt.close()

    tokens = []
    for text in df["analysis_text"].astype(str):
        tokens.extend(tokenize_uk(text))
    if tokens:
        common = Counter(tokens).most_common(15)
        words, vals = [x[0] for x in common], [x[1] for x in common]
        plt.figure(figsize=(10,7))
        plt.barh(words[::-1], vals[::-1])
        plt.title("Найчастотніші змістові слова")
        plt.tight_layout()
        plt.savefig(path/"top_keywords.png", dpi=220)
        plt.close()
