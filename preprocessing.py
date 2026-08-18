import re
import pandas as pd


def normalize_text(text: str) -> str:
    text = str(text or "").lower()
    text = re.sub(r"https?://\S+", " ", text)
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def prepare_articles(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy().fillna("")
    out["text"] = (out["title"].astype(str) + ". " + out["summary"].astype(str) + ". " + out["content"].astype(str)).map(normalize_text)
    return out[out["text"].str.len() >= 40].drop_duplicates(subset=["text"]).reset_index(drop=True)
