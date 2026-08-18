from dataclasses import dataclass
from typing import Iterable
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer
from sklearn.metrics import precision_recall_fscore_support


@dataclass
class NLIResult:
    label: str
    scores: dict[str, float]


class ClaimConflictDetector:
    LABELS = ["contradiction", "neutral", "entailment"]

    def __init__(self, model_name: str = "FacebookAI/roberta-large-mnli"):
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_name)
        self.model.eval()

    @torch.inference_mode()
    def compare(self, premise: str, hypothesis: str) -> NLIResult:
        inputs = self.tokenizer(premise, hypothesis, return_tensors="pt", truncation=True, max_length=512)
        probs = torch.softmax(self.model(**inputs).logits, dim=-1)[0].cpu().numpy()
        scores = {label: float(probs[i]) for i, label in enumerate(self.LABELS)}
        return NLIResult(label=max(scores, key=scores.get), scores=scores)

    def detect_conflicts(self, claims: Iterable[str], threshold: float = 0.70) -> list[dict]:
        claims = list(claims)
        alerts = []
        for i in range(len(claims)):
            for j in range(i + 1, len(claims)):
                result = self.compare(claims[i], claims[j])
                if result.label == "contradiction" and result.scores["contradiction"] >= threshold:
                    alerts.append({"claim_a": claims[i], "claim_b": claims[j], "confidence": result.scores["contradiction"]})
        return alerts


def evaluate_nli(predictions: list[str], gold: list[str]) -> dict:
    precision, recall, f1, _ = precision_recall_fscore_support(gold, predictions, labels=["contradiction"], average="binary", pos_label="contradiction", zero_division=0)
    return {"precision": precision, "recall": recall, "f1": f1}
