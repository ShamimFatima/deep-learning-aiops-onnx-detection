import json
import numpy as np
import onnxruntime as ort
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from prometheus_client import Counter, Histogram, generate_latest, CONTENT_TYPE_LATEST
from starlette.responses import Response

app = FastAPI(title="AIOps ONNX Anomaly Detector")
with open("/app/artifacts/scaler.json") as f:
    scaler = json.load(f)
with open("/app/artifacts/threshold.json") as f:
    threshold = json.load(f)["threshold"]

mean = np.array(scaler["mean"],dtype=np.float32)
std = np.array(scaler["std"],dtype=np.float32)
session = ort.InferenceSession("/app/artifacts/model.onnx",
                               providers=["CPUExecutionProvider"])

REQUESTS = Counter("anomaly_requests_total","Total scoring requests")
LATENCY = Histogram("anomaly_score_seconds","Scoring latency")

class Payload(BaseModel):
    window: list

@app.get("/health")
def health():
    return {"status":"healthy","model":"onnx"}

@app.post("/score")
def score(payload: Payload):
    REQUESTS.inc()
    with LATENCY.time():
        x = np.asarray(payload.window,dtype=np.float32)
        if x.shape != (32,4):
            raise HTTPException(400,"window must have shape 32x4")
        x = ((x-mean)/std).astype(np.float32)[None,:,:]
        reconstruction = session.run(None,{"window":x})[0]
        value = float(np.mean((reconstruction-x)**2))
        return {"anomaly_score":value,
                "threshold":threshold,
                "is_anomaly":bool(value>threshold)}

@app.get("/metrics")
def metrics():
    return Response(generate_latest(),media_type=CONTENT_TYPE_LATEST)
