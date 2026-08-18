import pandas as pd
import streamlit as st
from src.clustering import ArticleClusterer, cluster_stats
from src.config import Settings
from src.embeddings import VectorStore
from src.nli import ClaimConflictDetector
from src.preprocessing import prepare_articles
from src.rag import RAGEngine

st.set_page_config(page_title="Current Affairs Intelligence Engine", page_icon="🧠", layout="wide")
settings = Settings()
st.title("🧠 Current Affairs Intelligence Engine")
st.caption("Cluster news • retrieve evidence • detect conflicting claims")

@st.cache_data
def load_demo():
    return prepare_articles(pd.read_csv("data/sample_articles.csv").fillna(""))

@st.cache_resource
def build_store(df):
    return VectorStore(settings.embedding_model).build(df.to_dict("records"))

tab1, tab2, tab3 = st.tabs(["News Clustering", "RAG Research", "Claim Conflict"])

with tab1:
    st.subheader("Semantic news clustering")
    df = load_demo()
    threshold = st.slider("Cluster distance threshold", 0.30, 0.95, settings.cluster_distance, 0.01)
    clustered = ArticleClusterer(threshold).fit_predict(df)
    stats = cluster_stats(clustered)
    c1, c2, c3 = st.columns(3)
    c1.metric("Articles", len(clustered))
    c2.metric("Clusters", clustered.cluster_id.nunique())
    c3.metric("Redundancy reduction proxy", f"{clustered.attrs.get('redundancy_reduction', 0):.0%}")
    st.dataframe(stats, use_container_width=True, hide_index=True)
    selected = st.selectbox("Inspect a cluster", stats.cluster_id.tolist())
    st.dataframe(clustered[clustered.cluster_id == selected][["title", "source", "published", "url"]], use_container_width=True, hide_index=True)

with tab2:
    st.subheader("Retrieval-Augmented Research")
    rag = RAGEngine(build_store(load_demo()), settings.ollama_model)
    query = st.text_input("Ask a current-affairs research question", "What did the climate resilience programme focus on?")
    k = st.slider("Evidence documents", 1, 8, 4)
    if st.button("Retrieve + Generate"):
        answer, evidence = rag.generate(query, k=k)
        st.markdown("### Answer")
        st.write(answer)
        st.markdown("### Retrieved evidence")
        for i, item in enumerate(evidence, 1):
            with st.expander(f"[Source {i}] {item['title']}"):
                st.write(f"**Source:** {item['source']}")
                st.write(f"**Similarity:** {item['score']:.3f}")
                st.write(item["content"])
                st.write(item["url"])

with tab3:
    st.subheader("Claim-conflict detector")
    st.info("NLI detects textual relationships; a contradiction alert is not automatically proof that one claim is factually false.")
    claim_a = st.text_area("Claim A", "The central bank kept the benchmark interest rate unchanged.")
    claim_b = st.text_area("Claim B", "The central bank raised the benchmark interest rate.")
    threshold = st.slider("Contradiction confidence threshold", 0.50, 0.95, 0.70, 0.01)
    if st.button("Check claims"):
        with st.spinner("Loading NLI model and comparing claims..."):
            result = ClaimConflictDetector(settings.nli_model).compare(claim_a, claim_b)
        st.metric("Predicted relationship", result.label.upper())
        st.json(result.scores)
        if result.label == "contradiction" and result.scores["contradiction"] >= threshold:
            st.error("⚠️ Potential contradiction detected.")
        elif result.label == "entailment":
            st.success("The claims are likely compatible/entailing.")
        else:
            st.warning("No high-confidence contradiction detected.")
