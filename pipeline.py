import argparse
from pathlib import Path
from .clustering import ArticleClusterer
from .config import Settings
from .embeddings import VectorStore
from .ingestion import fetch_feeds, load_articles
from .preprocessing import prepare_articles


def main():
    parser = argparse.ArgumentParser(description="Current Affairs Intelligence Engine")
    parser.add_argument("--input", type=str, help="Existing CSV of articles.")
    parser.add_argument("--output", type=str, default="data/articles.csv")
    parser.add_argument("--max-articles", type=int, default=500)
    parser.add_argument("--build-index", action="store_true")
    args = parser.parse_args()
    settings = Settings()
    df = load_articles(args.input) if args.input else fetch_feeds(settings.feeds, max_articles=args.max_articles)
    if df.empty:
        raise SystemExit("No articles were collected.")
    clustered = ArticleClusterer(settings.cluster_distance).fit_predict(prepare_articles(df))
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    clustered.to_csv(output, index=False)
    print(f"Articles: {len(clustered)}")
    print(f"Clusters: {clustered.cluster_id.nunique()}")
    print(f"Redundancy reduction proxy: {clustered.attrs.get('redundancy_reduction', 0):.1%}")
    print(f"Saved: {output}")
    if args.build_index:
        VectorStore(settings.embedding_model).build(clustered.to_dict("records")).save("models/articles.faiss", "models/documents.npy")
        print("Saved FAISS index to models/articles.faiss")


if __name__ == "__main__":
    main()
