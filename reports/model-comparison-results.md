# Model comparison results

## Evaluation setup

The comparison used 163 training examples, 37 development examples, and the 100-row frozen human-labeled test set. The test file checksum matched the freeze manifest. Both models were fit on training rows only; emergency thresholds were selected on development data. The selected threshold was 0.55 for each model. The development split contains only three emergency examples, so threshold selection is uncertain.

## Frozen test results

| Model | Category macro-F1 (95% bootstrap interval) | Urgency macro-F1 (95% bootstrap interval) | Emergency recall |
|---|---:|---:|---:|
| TF-IDF + Logistic Regression | 0.763 (0.674–0.842) | 0.534 (0.402–0.630) | 6/24 (0.250; 95% Wilson interval 0.120–0.449) |
| Multilingual MiniLM embeddings + Logistic Regression | 0.867 (0.789–0.927) | 0.424 (0.311–0.516) | 13/24 (0.542; 95% Wilson interval 0.351–0.721) |

The multilingual encoder scored higher on category macro-F1 and emergency recall and lower on urgency macro-F1 on this test set. The emergency result still misses 11 of 24 labeled emergency cases. These small-set results do not establish production readiness or reliable real-world performance.

The test set remains frozen. These results are recorded as evaluation evidence and must not be used to choose thresholds, change model settings, or revise labels. Any further model changes require choices based on training and development data, followed by transparent reporting against the frozen test set.

## Scope and limitations

- The training data includes the 30-row synthetic pilot; the other rows are authored examples.
- The test set has 100 examples, with 24 emergency cases. Confidence intervals are wide.
- Urgency classification remains weak for both models.
- The encoder uses fixed pretrained embeddings; only the Logistic Regression heads were fitted on the training split.
- No prompted-model result is included. The adapter supports local Ollama, but that runtime and model were not available during this run.
- The prompted-model confidence and emergency values are model estimates, not calibrated probabilities.

Machine-readable metrics, per-label results, language breakdowns, and threshold selection details are in [`model-comparison.json`](model-comparison.json).
