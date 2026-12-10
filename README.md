# Deep Learning AIOps: ONNX Anomaly Detector

CPU-based PyTorch anomaly detection for service telemetry.

## Implemented
- Synthetic 14-day telemetry dataset
- Chronological split and train-only scaling
- PyTorch autoencoder training and evaluation
- ONNX export and numerical parity validation
- FastAPI inference using ONNX Runtime
- Docker deployment and Prometheus metrics

## API
- GET /health
- POST /score
- GET /metrics

## Scope limitation
Streamlined lab. MLflow registry, architecture comparison, full licence audit, load testing and production fault drills are not implemented.
