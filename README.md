# Deep Learning AIOps: ONNX Anomaly Detector

CPU-based telemetry anomaly detection using PyTorch, ONNX Runtime, FastAPI, Docker and MLflow.

## Implemented
- Synthetic 14-day telemetry dataset, chronological split and train-only scaling.
- PyTorch autoencoder training and evaluation.
- Two architecture candidates and metric comparison.
- ONNX export and numerical parity validation.
- MLflow experiment tracking, model registry and champion selection.
- FastAPI inference and Prometheus metrics.
- Hardened Docker deployment with non-root user, health check and resource limits.
- HTTP load test and startup-failure drill.
- Sample-level training/serving scaler-skew demonstration.

## API
- GET /health
- POST /score
- GET /metrics

## Remaining validation
Full test-week serving-parity replay has not yet been completed. The scaler-skew drill was sample-level, not a full-dataset replay. Licence metadata has been generated, but a complete compliance audit is not claimed.
