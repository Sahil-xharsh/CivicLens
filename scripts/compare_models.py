import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from civiclens.baseline import TfidfComplaintBaseline  # noqa: E402
from civiclens.data import DatasetError, load_dataset  # noqa: E402
from civiclens.encoder import MultilingualEncoderClassifier  # noqa: E402
from civiclens.evaluation import evaluate_development, evaluate_split, select_emergency_threshold  # noqa: E402
from civiclens.prompted import OllamaPromptClassifier  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-dev", type=Path, default=ROOT / "data/processed/train_dev.csv")
    parser.add_argument("--test", type=Path, default=ROOT / "data/processed/test.csv")
    parser.add_argument("--manifest", type=Path, default=ROOT / "data/processed/test-manifest.json")
    parser.add_argument("--output", type=Path, default=ROOT / "reports/model-comparison.json")
    parser.add_argument("--encoder-name", default="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2")
    parser.add_argument("--prompt-model", help="Optional local Ollama model name, for example qwen3:4b")
    parser.add_argument("--ollama-url", default="http://localhost:11434")
    parser.add_argument("--request-timeout", type=float, default=120.0)
    args = parser.parse_args()

    try:
        test_hash = hashlib.sha256(args.test.read_bytes()).hexdigest()
        manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
        if manifest.get("sha256") != test_hash:
            raise DatasetError("Frozen test checksum does not match the manifest.")
        train_dev = load_dataset(args.train_dev)
        test_rows = load_dataset(args.test)
        if any(row["split"] == "test" for row in train_dev):
            raise DatasetError("Train/dev input must not contain test rows.")
        if any(row["split"] != "test" for row in test_rows):
            raise DatasetError("Test input must contain only test rows.")
        if len(test_rows) != manifest.get("rows"):
            raise DatasetError("Test row count does not match the freeze manifest.")
        train_rows = [row for row in train_dev if row["split"] == "train"]
        dev_rows = [row for row in train_dev if row["split"] == "dev"]
        if not train_rows or not dev_rows:
            raise DatasetError("Both train and dev rows are required.")

        models = {
            "tfidf_logistic_regression": TfidfComplaintBaseline().fit(train_rows),
            "multilingual_encoder": MultilingualEncoderClassifier(args.encoder_name).fit(train_rows),
        }
        if args.prompt_model:
            models["prompted_local_model"] = OllamaPromptClassifier(
                args.prompt_model, base_url=args.ollama_url, timeout=args.request_timeout
            )

        results = {}
        for name, model in models.items():
            threshold_selection = select_emergency_threshold(model, dev_rows)
            threshold = threshold_selection["threshold"]
            results[name] = {
                "model": getattr(model, "model_name", getattr(model, "model", name)),
                "threshold_selection": threshold_selection,
                "development_metrics": evaluate_development(model, dev_rows, emergency_threshold=threshold),
                "test_metrics": evaluate_split(model, test_rows, split="test", emergency_threshold=threshold),
            }
    except (DatasetError, OSError, ValueError, RuntimeError, json.JSONDecodeError) as error:
        print(f"Model comparison failed: {error}", file=sys.stderr)
        return 1

    report = {
        "training_count": len(train_rows),
        "development_count": len(dev_rows),
        "test_count": len(test_rows),
        "test_manifest_sha256": test_hash,
        "models": results,
        "limitations": [
            "The frozen test split was evaluated only after each model's threshold was selected on development data.",
            "The training split includes the synthetic pilot; results measure this authored dataset only.",
            "The multilingual encoder is a fixed embedding model; logistic-regression heads use training rows only.",
            "Prompted-model probabilities and confidence are model-reported estimates, not calibrated probabilities.",
            "The prompted model is local through Ollama; no hosted inference cost is incurred by this comparison.",
        ],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote model comparison to {args.output}")
    print(json.dumps({name: value["test_metrics"] for name, value in results.items()}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
