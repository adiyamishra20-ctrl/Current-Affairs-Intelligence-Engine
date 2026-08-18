from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
MODEL_DIR = ROOT / "models"

DEFAULT_FEEDS = [
    "https://feeds.bbci.co.uk/news/world/rss.xml",
    "https://feeds.bbci.co.uk/news/business/rss.xml",
    "https://feeds.bbci.co.uk/news/science_and_environment/rss.xml",
]

@dataclass
class Settings:
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    nli_model: str = "FacebookAI/roberta-large-mnli"
    ollama_model: str = "llama3"
    cluster_distance: float = 0.72
    request_timeout: int = 15
    feeds: list[str] = field(default_factory=lambda: DEFAULT_FEEDS.copy())
