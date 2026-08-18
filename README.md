# Current Affairs Intelligence Engine

An end-to-end NLP pipeline for collecting, clustering, retrieving, and checking contradictions across current-affairs articles.

## What this project demonstrates

- **News ingestion:** RSS feeds and HTML pages with `requests`, `BeautifulSoup`, and `feedparser`
- **Semantic clustering:** TF-IDF + cosine similarity + agglomerative clustering to group near-duplicate stories
- **RAG retrieval:** FAISS vector index with Sentence Transformers
- **LLM synthesis:** optional Llama 3 through Ollama
- **Claim conflict detection:** Hugging Face NLI model (`FacebookAI/roberta-large-mnli`)
- **Streamlit dashboard:** inspect clusters, retrieve evidence, and test conflicting claims
- **Evaluation:** small labeled benchmark for retrieval and NLI precision/recall/F1

> Resume metrics should be treated as observed/project targets only when backed by a documented labeled evaluation set. This repository does not hard-code an unsupported 80% precision claim.

## Architecture

```text
RSS / Web pages
      |
      v
+-------------------+
| News Ingestion    |
| BeautifulSoup     |
| feedparser        |
+---------+---------+
          |
          v
+-------------------+
| Cleaning &        |
| Deduplication     |
+---------+---------+
          |
          v
+-------------------+
| Article Clustering|
| TF-IDF + cosine   |
+---------+---------+
          |
          +----------------------+
          |                      |
          v                      v
   FAISS Vector Store      Cluster summaries
          |
          v
+-------------------+
| RAG Retriever     |
| SentenceTransform |
+---------+---------+
          |
          v
+-------------------+
| Optional Llama 3  |
| via Ollama        |
+-------------------+

Claims -> NLI pairwise comparison -> contradiction alerts
```

## Quick start

### 1. Create an environment

```bash
python -m venv .venv
# Windows
.venv\\Scripts\\activate
# macOS/Linux
source .venv/bin/activate

pip install -r requirements.txt
```

### 2. Run the dashboard

```bash
streamlit run app.py
```

The app works in **demo mode** using `data/sample_articles.csv`.

### 3. Fetch live news

```bash
python -m src.pipeline --max-articles 500 --output data/articles.csv
```

Then build the cluster and vector indexes:

```bash
python -m src.pipeline --input data/articles.csv --build-index
```

### 4. Optional Llama 3 RAG generation

Install Ollama and pull a local model:

```bash
ollama pull llama3
```

The retrieval pipeline itself does **not** require an LLM.

## Project structure

```text
current_affairs_intelligence_engine/
├── app.py
├── requirements.txt
├── .gitignore
├── LICENSE
├── README.md
├── data/
│   ├── sample_articles.csv
│   ├── evaluation_queries.csv
│   └── nli_eval.csv
├── models/
│   └── .gitkeep
├── notebooks/
│   └── 01_pipeline_walkthrough.ipynb
├── src/
│   ├── __init__.py
│   ├── config.py
│   ├── ingestion.py
│   ├── preprocessing.py
│   ├── clustering.py
│   ├── embeddings.py
│   ├── rag.py
│   ├── nli.py
│   └── pipeline.py
└── tests/
    └── test_pipeline.py
```

## Reproducing the resume-style metrics

### Redundancy reduction

The clustering module reports:

`redundancy_reduction = 1 - unique_clusters / articles`

This is an operational proxy. For a defensible resume claim, use a human-labeled duplicate/near-duplicate benchmark and report the methodology.

### RAG retrieval

Evaluate `Recall@K` and `MRR` using a labeled query-to-document benchmark in `data/evaluation_queries.csv`.

### Claim conflict detection

Use `data/nli_eval.csv` with manually verified claim pairs. The NLI module exposes precision/recall/F1 evaluation helpers.

## Data and responsible use

The included sample data is synthetic/demo content. Live ingestion depends on the public feeds you configure and should respect their terms, robots policies, and rate limits.

NLI models detect textual relationships; they do **not** establish factual truth. A contradiction alert should be reviewed against the underlying sources.

## Suggested GitHub description

> End-to-end current affairs intelligence engine using web scraping, semantic clustering, FAISS RAG retrieval, Llama 3, and Hugging Face NLI for contradiction detection.
