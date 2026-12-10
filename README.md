# Deep Learning AIOps: ONNX Anomaly Detector

CPU-based telemetry anomaly detection using PyTorch, ONNX Runtime,
FastAPI, Docker and MLflow.

## Implemented and tested
- Synthetic 14-day telemetry dataset and chronological data split.
- Train-only scaling and sliding-window generation.
- PyTorch autoencoder training and binary anomaly evaluation.
- Two architecture candidates with MLflow tracking and registry.
- Champion alias selection based on measured F1.
- ONNX export, graph validation and numerical parity.
- FastAPI inference with Prometheus metrics.
- Hardened Docker deployment with non-root user and resource limits.
- HTTP load test: 2,000 requests, zero failures.
- Startup-failure fault drill.
- Full serving replay: 10,049 windows, score difference 0.0,
  flag agreement 100%.
- Full training/serving scaler-skew fault drill: 10,049 windows;
  parity failure detected as expected.
- Per-incident recall evaluation.
- PyTorch versus ONNX Runtime latency benchmark.
- PyTorch thread-scaling benchmark.

## Incident recall
| Incident | Recall |
|---|---:|
| CPU | 97.25% |
| Latency | 100% |
| Error rate | 100% |
| Memory | 84.25% |

## Performance evidence
See:
- artifacts/latency_benchmark.json
- artifacts/thread_scaling.json
- artifacts/replay_results.json
- artifacts/skew_replay_results.json
- artifacts/incident_type_recall.json

## API
- GET /health
- POST /score
- GET /metrics

## Dependencies and licences
- requirements.lock: main CPU environment.
- requirements-mlflow.lock: MLflow environment.
- licenses.csv and licenses-mlflow.csv: generated licence inventories.

Licence inventories are evidence for review, not a legal compliance
certification. Review third-party runtime notices and applicable terms.

## Final status
Core training, model evaluation, ONNX serving, full replay,
performance benchmarks and fault drills have been implemented.
Final acceptance against every original lab checklist item is
still required before submission.
