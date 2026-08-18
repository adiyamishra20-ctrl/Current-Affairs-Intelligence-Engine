import pandas as pd
from src.clustering import ArticleClusterer
from src.preprocessing import normalize_text, prepare_articles


def test_normalize_text():
    assert normalize_text("Hello, WORLD! https://example.com") == "hello world"


def test_prepare_articles():
    df = pd.DataFrame([{"title":"A","summary":"A long enough summary about current affairs.","content":"More content here.","source":"X","url":"https://example.com/a","published":"2026-01-01"}])
    out = prepare_articles(df)
    assert len(out) == 1
    assert "text" in out.columns


def test_clustering():
    df = pd.DataFrame([
        {"title":"Climate programme","summary":"climate city resilience","content":"heat action plans","source":"A","url":"1","published":""},
        {"title":"Climate resilience","summary":"city climate programme","content":"heat action plans","source":"B","url":"2","published":""},
        {"title":"Football match","summary":"football tournament","content":"team won match","source":"C","url":"3","published":""},
    ])
    out = ArticleClusterer(0.8).fit_predict(prepare_articles(df))
    assert "cluster_id" in out
    assert len(out) == 3
