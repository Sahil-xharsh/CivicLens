# CivicLens

CivicLens is a portfolio research project for classifying civic complaints and identifying cases that may need human review.

## Current status

- The label guide, dataset validator, and provenance records are in place.
- The dataset has 300 rows: 170 human-labeled train/development examples, the 30-row synthetic pilot, and 100 human-labeled frozen test examples.
- TF-IDF and Logistic Regression and a multilingual encoder have been compared on the frozen test set. The encoder scored category macro-F1 0.867 and emergency recall 13/24 (0.542), while urgency macro-F1 was 0.424. Full results and limitations are documented in `reports/model-comparison-results.md`.
- Deterministic human-review policy, FastAPI text and image endpoints, and Streamlit demo are implemented. The text flow is locally smoke-checked; image generation still needs its model weights on first use. The policy is an unvalidated research heuristic; the demo is not a live civic service.

## Setup

Create an isolated Python environment and install the project dependencies:

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
```

## Dataset check

```powershell
.venv\Scripts\python scripts/check_dataset.py
```

The report checks provenance, split integrity, counts, and possible cross-split text variants. It also verifies the checksum for the frozen test file.

## Baseline reports

The development report fits on train rows and reports dev metrics:

```powershell
.venv\Scripts\python scripts/train_baseline.py
```

The frozen test report selects its emergency threshold from dev, verifies the test checksum, fits on train, and evaluates once on test:

```powershell
.venv\Scripts\python scripts/evaluate_baseline.py
```

The test report is written to `reports/baseline-test-report.json`. Results describe this authored dataset and do not establish real-world service performance.

## Model comparison

The comparison fits the TF-IDF baseline and a multilingual sentence encoder on train rows, selects each emergency threshold on development rows, verifies the frozen test checksum, and evaluates the same test split:

```powershell
.venv\Scripts\python scripts/compare_models.py
```

The encoder model is downloaded on first use. The report is written to `reports/model-comparison.json`. To include a locally installed Ollama model, provide its local model name:

```powershell
.venv\Scripts\python scripts/compare_models.py --prompt-model qwen3:4b
```

Prompt calls are cached during a run. The prompted model's confidence and emergency score are model estimates and are not calibrated probabilities. The comparison evaluates the frozen test data after threshold selection on development data and does not use test results for tuning.

## Text API and demo

The deterministic review policy sends predicted emergency risks, critical urgency, borderline emergency scores, and low category confidence to human review. Other results receive a suggested category route. This policy is a research-demo heuristic, not a validated operational protocol.

Start the local API in one PowerShell terminal:

```powershell
.venv\Scripts\python scripts/serve_api.py
```

Open a second terminal and start the Streamlit text demo:

```powershell
.venv\Scripts\python -m streamlit run app/streamlit_app.py
```

The API provides `GET /health`, `POST /classify`, and `POST /classify-image`, with interactive documentation at `http://127.0.0.1:8000/docs`. The baseline is fitted on the training split when the first classification request arrives. The image endpoint accepts JPEG, PNG, and WebP files up to 8 MB and 20 megapixels. It uses the local `Salesforce/blip-image-captioning-base` model; model weights download on first use. The generated caption is sent through the same text classifier and review policy as text input. Review the image and caption because captions can omit or invent details.
