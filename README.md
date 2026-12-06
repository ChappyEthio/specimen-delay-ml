# specimen-delay-ml

Predict which lab specimens will arrive late, before they leave the health facility.

Inspired by real work on an SMS-driven specimen referral system that moved 8,256 samples from 99 health facilities. A sample that reaches the lab late can be rejected, so a test result is lost and the patient has to come back. If you flag risky shipments early, someone can call the courier, change the route or hold the sample.

```
 generate.py           Kafka                  features.py (Spark)          train.py (TensorFlow)
 synthetic events ──▶  topic: specimen-events ──▶  clean, dedupe, features ──▶  neural net ──▶ model + metrics
                                                  train/test Parquet
```

## Results

On 20,000 synthetic events (3,971 held-out test specimens):

| Metric | Value |
|---|---|
| ROC AUC | 0.971 |
| Accuracy | 90.1% (always guessing the most common answer: 54.4%) |
| Precision (late) | 91.1% |
| Recall (late) | 86.8% |

## What each part does

- **`src/generate.py`** simulates shipments from 99 facilities. Delivery time depends on distance, courier type, rain (rural roads suffer more), lab backlog, weekend pickups and missing the 4 pm courier cut-off. It sends the events to Kafka, or writes them to a file.
- **`src/features.py`** is a Spark job. It reads from Kafka (or a file), drops bad and duplicate rows, and builds time, facility-level and one-hot features. It then writes a deterministic 80/20 train/test split as Parquet. `delivery_hours` is deliberately excluded: it's only known after delivery, so using it would leak the answer.
- **`src/train.py`** trains a Keras model (normalisation layer, two dense layers, dropout), evaluates it on the test split, and saves the model and `metrics.json`.
- **`tests/`** has 9 pytest tests, covering determinism, label correctness, schema, de-duplication, weekend/cut-off flags, split integrity, and whether the model beats the baseline. CI runs them on every push.

## Run it

Requirements: Python 3.10–3.12, Java 17+, Docker (for Kafka). On Windows, use WSL2.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pytest -q                                   # 9 tests, no Kafka needed

docker compose up -d                        # start Kafka on localhost:9092
python -m src.generate --kafka localhost:9092 --n 20000
python -m src.features --kafka localhost:9092 --out data/features
python -m src.train --features data/features --model models/late_model.keras
docker compose down
```

No Docker? Use a file instead of Kafka:

```bash
python -m src.generate --out data/events.jsonl --n 20000
python -m src.features --input data/events.jsonl --out data/features
python -m src.train
```

## Ideas for next steps

- Swap the batch Spark read for Structured Streaming and score specimens live
- Serve the model behind a small FastAPI endpoint
- Add SHAP explanations so a coordinator can see *why* a specimen was flagged

The data is synthetic. No patient information is used.
