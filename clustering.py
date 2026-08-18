import numpy as np
import pandas as pd
from sklearn.cluster import AgglomerativeClustering
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


class ArticleClusterer:
    def __init__(self, distance_threshold: float = 0.72):
        self.distance_threshold = distance_threshold
        self.vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), min_df=1, max_df=0.95)

    def fit_predict(self, df: pd.DataFrame) -> pd.DataFrame:
        out = df.copy()
        matrix = self.vectorizer.fit_transform(out["text"])
        similarity = cosine_similarity(matrix)
        distance = 1 - similarity
        np.fill_diagonal(distance, 0)
        try:
            model = AgglomerativeClustering(metric="precomputed", linkage="average", distance_threshold=self.distance_threshold, n_clusters=None)
        except TypeError:
            model = AgglomerativeClustering(affinity="precomputed", linkage="average", distance_threshold=self.distance_threshold, n_clusters=None)
        out["cluster_id"] = model.fit_predict(distance)
        n_articles, n_clusters = len(out), out["cluster_id"].nunique()
        out.attrs["redundancy_reduction"] = 0 if n_articles == 0 else 1 - n_clusters / n_articles
        return out


def cluster_stats(df: pd.DataFrame) -> pd.DataFrame:
    return df.groupby("cluster_id").agg(article_count=("title", "size"), sources=("source", "nunique"), representative_title=("title", "first")).sort_values("article_count", ascending=False).reset_index()
