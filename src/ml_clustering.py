import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.cluster import KMeans
from src.stopwords_uk import UKRAINIAN_STOPWORDS

class MLNarrativeClusterer:
    def __init__(self, n_clusters=None):
        self.n_clusters = n_clusters

    def fit_predict(self, df, text_column="analysis_text"):
        result = df.copy()
        texts = result[text_column].fillna("").astype(str).tolist()
        if len(texts) < 3:
            result["ml_cluster_id"] = 0
            return result, pd.DataFrame([{"ml_cluster_id":0, "message_count":len(texts), "cluster_keywords":"", "dominant_narrative":""}])

        n_clusters = self.n_clusters or min(6, max(2, len(texts)//5))
        n_clusters = min(n_clusters, len(texts))
        vectorizer = TfidfVectorizer(max_features=7000, ngram_range=(1,2), stop_words=list(UKRAINIAN_STOPWORDS),
                                     token_pattern=r"(?u)\b[а-яіїєґa-zA-Z][а-яіїєґa-zA-Z'-]{2,}\b")
        matrix = vectorizer.fit_transform(texts)
        model = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
        labels = model.fit_predict(matrix)
        result["ml_cluster_id"] = labels
        feature_names = vectorizer.get_feature_names_out()
        rows = []
        for cid in sorted(result["ml_cluster_id"].unique()):
            cluster = result[result["ml_cluster_id"] == cid]
            idx = cluster.index.tolist()
            scores = matrix[idx].mean(axis=0).A1
            top = scores.argsort()[::-1][:12]
            keywords = ", ".join([feature_names[i] for i in top if scores[i] > 0])
            dominant = cluster["narrative_name"].mode().iloc[0] if "narrative_name" in cluster and not cluster["narrative_name"].mode().empty else ""
            rows.append({"ml_cluster_id": int(cid), "message_count": int(len(cluster)),
                         "cluster_keywords": keywords, "dominant_narrative": dominant,
                         "avg_risk_score": round(float(cluster["risk_score"].mean()), 3)})
        return result, pd.DataFrame(rows).sort_values("message_count", ascending=False).reset_index(drop=True)
