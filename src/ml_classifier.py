from pathlib import Path
import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score
from src.stopwords_uk import UKRAINIAN_STOPWORDS
from src.text_utils import clean_for_analysis

LABEL_UK = {"credible":"достовірне повідомлення", "disinfo":"потенційна дезінформація"}

class MLDisinformationClassifier:
    def __init__(self, model_path, train_path):
        self.model_path = Path(model_path)
        self.train_path = Path(train_path)
        self.pipeline = None
        self.metrics = {}

    def load_or_train(self, force_train=False):
        if self.model_path.exists() and not force_train:
            saved = joblib.load(self.model_path)
            self.pipeline = saved["pipeline"]
            self.metrics = saved.get("metrics", {})
            return self
        return self.train()

    def train(self):
        train_path = self.train_path
        if not train_path.exists():
            fallback_path = Path("data/training_data.csv")
            if fallback_path.exists():
                train_path = fallback_path
            else:
                raise FileNotFoundError(f"Навчальний датасет не знайдено: {self.train_path}")

        try:
            df = pd.read_csv(train_path, encoding="utf-8-sig")
        except UnicodeDecodeError:
            df = pd.read_csv(train_path, encoding="utf-8")

        if "text" not in df.columns or "label" not in df.columns:
            raise ValueError("Навчальний датасет має містити колонки text і label")

        df = df[["text", "label"]].dropna()
        df["text"] = df["text"].astype(str)
        df["label"] = df["label"].astype(str).str.lower().str.strip()
        df = df[df["text"].str.len() > 20]
        df = df[df["label"].isin(["credible", "disinfo"])]

        if df["label"].nunique() < 2:
            fallback_path = Path("data/training_data.csv")
            if fallback_path.exists() and fallback_path != train_path:
                fallback_df = pd.read_csv(fallback_path, encoding="utf-8-sig")
                df = pd.concat([df, fallback_df[["text", "label"]]], ignore_index=True)
                df = df.dropna()
                df["label"] = df["label"].astype(str).str.lower().str.strip()
                df = df[df["label"].isin(["credible", "disinfo"])]

        texts = df["text"].fillna("").astype(str).apply(clean_for_analysis)
        labels = df["label"].astype(str)
        self.pipeline = Pipeline([
            ("tfidf", TfidfVectorizer(max_features=7000, ngram_range=(1,2), stop_words=list(UKRAINIAN_STOPWORDS),
                                      token_pattern=r"(?u)\b[а-яіїєґa-zA-Z][а-яіїєґa-zA-Z'-]{2,}\b")),
            ("clf", LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42))
        ])
        try:
            xtr, xt, ytr, yt = train_test_split(texts, labels, test_size=0.25, stratify=labels, random_state=42)
            self.pipeline.fit(xtr, ytr)
            pred = self.pipeline.predict(xt)
            self.metrics = {"accuracy": round(float(accuracy_score(yt, pred)), 3),
                            "f1_macro": round(float(f1_score(yt, pred, average="macro")), 3),
                            "train_size": int(len(xtr)), "test_size": int(len(xt))}
            self.pipeline.fit(texts, labels)
        except Exception:
            self.pipeline.fit(texts, labels)
            self.metrics = {"accuracy": None, "f1_macro": None, "train_size": int(len(texts)), "test_size": 0}
        self.model_path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump({"pipeline": self.pipeline, "metrics": self.metrics}, self.model_path)
        return self

    def predict_dataframe(self, df, text_column="analysis_text"):
        result = df.copy()
        texts = result[text_column].fillna("").astype(str)
        labels = self.pipeline.predict(texts)
        result["ml_label"] = labels
        result["predicted_class"] = [LABEL_UK.get(x, x) for x in labels]
        proba = self.pipeline.predict_proba(texts)
        classes = list(self.pipeline.named_steps["clf"].classes_)
        conf, risk = [], []
        for row, label in zip(proba, labels):
            conf.append(round(float(row[classes.index(label)]), 3))
            risk.append(round(float(row[classes.index("disinfo")]) if "disinfo" in classes else 0.5, 3))
        result["confidence"] = conf
        result["risk_score"] = risk
        return result
