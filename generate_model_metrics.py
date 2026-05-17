import os
import json
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    confusion_matrix,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_curve,
    roc_auc_score
)


BASE_DIR = os.path.abspath(os.path.dirname(__file__))

DATA_PATH = os.path.join(BASE_DIR, "data", "training_data_extended.csv")
FALLBACK_DATA_PATH = os.path.join(BASE_DIR, "data", "training_data.csv")

RESULTS_DIR = os.path.join(BASE_DIR, "results")
METRICS_DIR = os.path.join(RESULTS_DIR, "metrics")

os.makedirs(METRICS_DIR, exist_ok=True)


def clean_text(text):
    text = str(text or "").lower()
    return text.strip()


def load_dataset():
    if os.path.exists(DATA_PATH):
        path = DATA_PATH
    elif os.path.exists(FALLBACK_DATA_PATH):
        path = FALLBACK_DATA_PATH
    else:
        raise FileNotFoundError("Не знайдено training_data_extended.csv або training_data.csv")

    try:
        df = pd.read_csv(path, encoding="utf-8")
    except UnicodeDecodeError:
        df = pd.read_csv(path, encoding="utf-8-sig")

    if "text" not in df.columns or "label" not in df.columns:
        raise ValueError("У датасеті мають бути колонки text і label")

    df = df[["text", "label"]].copy()
    df = df.dropna(subset=["text", "label"])

    df["text"] = df["text"].astype(str)
    df["label"] = df["label"].astype(str).str.lower().str.strip()

    df = df[df["text"].str.len() > 20]
    df = df[df["label"].isin(["credible", "disinfo"])]

    if df["label"].nunique() < 2:
        raise ValueError("У датасеті мають бути два класи: credible і disinfo")

    return df


def build_model():
    model = Pipeline([
        (
            "tfidf",
            TfidfVectorizer(
                preprocessor=clean_text,
                ngram_range=(1, 2),
                max_features=12000,
                min_df=1
            )
        ),
        (
            "classifier",
            LogisticRegression(
                max_iter=1000,
                class_weight="balanced"
            )
        )
    ])

    return model


def save_confusion_matrix(y_test, y_pred):
    labels = ["credible", "disinfo"]
    cm = confusion_matrix(y_test, y_pred, labels=labels)

    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(cm)

    ax.set_title("Матриця помилок моделі класифікації")
    ax.set_xlabel("Передбачений клас")
    ax.set_ylabel("Справжній клас")

    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(["Достовірне", "Дезінформація"])
    ax.set_yticklabels(["Достовірне", "Дезінформація"])

    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(
                j,
                i,
                str(cm[i, j]),
                ha="center",
                va="center",
                fontsize=14
            )

    fig.colorbar(im, ax=ax)
    plt.tight_layout()

    output_path = os.path.join(METRICS_DIR, "confusion_matrix.png")
    plt.savefig(output_path, dpi=300)
    plt.close()

    return output_path


def save_classification_metrics(y_test, y_pred):
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred, pos_label="disinfo", zero_division=0)
    recall = recall_score(y_test, y_pred, pos_label="disinfo", zero_division=0)
    f1 = f1_score(y_test, y_pred, pos_label="disinfo", zero_division=0)

    metric_names = ["Accuracy", "Precision", "Recall", "F1-score"]
    metric_values = [accuracy, precision, recall, f1]

    fig, ax = plt.subplots(figsize=(7, 5))
    bars = ax.bar(metric_names, metric_values)

    ax.set_title("Основні метрики якості моделі машинного навчання")
    ax.set_ylabel("Значення")
    ax.set_ylim(0, 1.05)

    for bar, value in zip(bars, metric_values):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            value + 0.02,
            f"{value:.2f}",
            ha="center",
            va="bottom",
            fontsize=12
        )

    plt.tight_layout()

    output_path = os.path.join(METRICS_DIR, "classification_metrics.png")
    plt.savefig(output_path, dpi=300)
    plt.close()

    metrics_json_path = os.path.join(METRICS_DIR, "classification_metrics.json")

    with open(metrics_json_path, "w", encoding="utf-8") as file:
        json.dump(
            {
                "accuracy": round(accuracy, 4),
                "precision": round(precision, 4),
                "recall": round(recall, 4),
                "f1_score": round(f1, 4)
            },
            file,
            ensure_ascii=False,
            indent=4
        )

    return output_path, metrics_json_path


def save_roc_curve(y_test, y_proba):
    y_true_binary = [1 if label == "disinfo" else 0 for label in y_test]

    fpr, tpr, _ = roc_curve(y_true_binary, y_proba)
    auc_value = roc_auc_score(y_true_binary, y_proba)

    fig, ax = plt.subplots(figsize=(6, 5))

    ax.plot(fpr, tpr, label=f"AUC = {auc_value:.2f}")
    ax.plot([0, 1], [0, 1], linestyle="--")

    ax.set_title("ROC-крива моделі класифікації")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.legend(loc="lower right")
    ax.grid(True)

    plt.tight_layout()

    output_path = os.path.join(METRICS_DIR, "roc_curve.png")
    plt.savefig(output_path, dpi=300)
    plt.close()

    return output_path


def main():
    print("1. Завантаження датасету...")
    df = load_dataset()

    print(f"Кількість записів у датасеті: {len(df)}")
    print("Розподіл класів:")
    print(df["label"].value_counts())

    X_train, X_test, y_train, y_test = train_test_split(
        df["text"],
        df["label"],
        test_size=0.25,
        random_state=42,
        stratify=df["label"]
    )

    print("2. Навчання моделі...")
    model = build_model()
    model.fit(X_train, y_train)

    print("3. Отримання прогнозів...")
    y_pred = model.predict(X_test)

    classes = list(model.classes_)

    if "disinfo" not in classes:
        raise ValueError("Клас disinfo не знайдено в моделі")

    disinfo_index = classes.index("disinfo")
    y_proba = model.predict_proba(X_test)[:, disinfo_index]

    print("4. Створення графіків...")

    confusion_matrix_path = save_confusion_matrix(y_test, y_pred)
    metrics_path, metrics_json_path = save_classification_metrics(y_test, y_pred)
    roc_path = save_roc_curve(y_test, y_proba)

    print("Готово. Файли створено:")
    print(confusion_matrix_path)
    print(metrics_path)
    print(roc_path)
    print(metrics_json_path)


if __name__ == "__main__":
    main()
