from __future__ import annotations

from importlib import import_module

from civiclens.baseline import Prediction
from civiclens.taxonomy import CATEGORIES, URGENCY_LEVELS


class MultilingualEncoderClassifier:
    """Classify complaints from frozen multilingual sentence embeddings.

    The encoder is not fine-tuned. Logistic regression heads are fitted only
    to the supplied training split.
    """

    def __init__(
        self,
        model_name: str = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
    ) -> None:
        try:
            SentenceTransformer = import_module("sentence_transformers").SentenceTransformer
        except ImportError as error:
            raise RuntimeError(
                "Install the optional sentence-transformers dependency to use the encoder."
            ) from error

        from sklearn.linear_model import LogisticRegression

        self._encoder = SentenceTransformer(model_name)
        self._category_model = LogisticRegression(class_weight="balanced", max_iter=1000, random_state=42)
        self._urgency_model = LogisticRegression(class_weight="balanced", max_iter=1000, random_state=42)
        self._emergency_model = LogisticRegression(class_weight="balanced", max_iter=1000, random_state=42)
        self._fitted = False
        self.model_name = model_name

    def fit(self, rows: list[dict]) -> "MultilingualEncoderClassifier":
        if not rows:
            raise ValueError("Training rows cannot be empty.")
        invalid = [row.get("complaint_id", "?") for row in rows if row.get("split") != "train"]
        if invalid:
            raise ValueError("Encoder fitting accepts training rows only; rejected: " + ", ".join(invalid))
        embeddings = self._encode([row["text"] for row in rows])
        self._category_model.fit(embeddings, [row["category"] for row in rows])
        self._urgency_model.fit(embeddings, [row["urgency"] for row in rows])
        self._emergency_model.fit(embeddings, ["true" if row["is_emergency"] else "false" for row in rows])
        self._fitted = True
        return self

    def _encode(self, texts: list[str]):
        return self._encoder.encode(texts, convert_to_numpy=True, normalize_embeddings=True, show_progress_bar=False)

    def predict_many(self, texts: list[str], *, emergency_threshold: float = 0.5) -> list[Prediction]:
        if not self._fitted:
            raise RuntimeError("Call fit with training rows before prediction.")
        if not 0 <= emergency_threshold <= 1:
            raise ValueError("emergency_threshold must be between 0 and 1.")
        if any(not text.strip() for text in texts):
            raise ValueError("Complaint text cannot be empty.")
        if not texts:
            return []
        embeddings = self._encode(texts)
        category_probabilities = self._category_model.predict_proba(embeddings)
        emergency_classes = list(self._emergency_model.classes_)
        emergency_index = emergency_classes.index("true")
        emergency_probabilities = self._emergency_model.predict_proba(embeddings)[:, emergency_index]
        urgency_values = self._urgency_model.predict(embeddings)
        results = []
        for index, probabilities in enumerate(category_probabilities):
            category_index = int(probabilities.argmax())
            emergency_probability = float(emergency_probabilities[index])
            results.append(Prediction(
                category=str(self._category_model.classes_[category_index]),
                urgency=str(urgency_values[index]),
                is_emergency=emergency_probability >= emergency_threshold,
                emergency_probability=emergency_probability,
                confidence=float(probabilities[category_index]),
            ))
        return results


__all__ = ["CATEGORIES", "URGENCY_LEVELS", "MultilingualEncoderClassifier"]
