import os, json, random, time
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
import onnx
import onnxruntime as ort

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.set_num_threads(2)

os.makedirs("data", exist_ok=True)
os.makedirs("artifacts", exist_ok=True)

DAY, WINDOW = 1440, 32
n = 14 * DAY
rng = np.random.default_rng(SEED)
t = np.arange(n)
daily = np.sin(2 * np.pi * t / DAY - np.pi / 2)
peak = np.clip(daily, 0, None)

cpu = 35 + 20*daily + rng.normal(0, 3, n)
mem = 55 + 5*daily + rng.normal(0, 1.5, n)
lat = 120 + 40*peak + rng.normal(0, 8, n)
err = 0.5 + 0.2*peak + np.abs(rng.normal(0, 0.1, n))
labels = np.zeros(n, dtype=np.int64)

events = [
    (7,10,60,"cpu"), (7,20,120,"lat"),
    (8,3,60,"err"), (8,14,180,"mem"),
    (9,9,90,"cpu"), (9,18,90,"lat"),
    (10,6,60,"err"), (10,15,150,"mem"),
    (11,11,120,"cpu"), (12,2,150,"lat"),
    (12,13,90,"err"), (13,8,180,"mem")
]
for day,hour,duration,kind in events:
    start = day*DAY + hour*60
    sl = slice(start, start+duration)
    if kind == "cpu": cpu[sl] += 40
    elif kind == "lat": lat[sl] *= 3
    elif kind == "err": err[sl] += 8
    else: mem[sl] += np.linspace(0,35,duration)
    labels[sl] = 1

values = np.column_stack([
    np.clip(cpu,0,100), np.clip(mem,0,100), lat, err
]).astype(np.float32)

np.savetxt("data/telemetry.csv", values, delimiter=",",
           header="cpu_pct,mem_pct,latency_ms,error_rate_pct", comments="")
np.save("data/labels.npy", labels)

train, val, test = values[:5*DAY], values[5*DAY:7*DAY], values[7*DAY:]
mean = train.mean(axis=0)
std = np.maximum(train.std(axis=0), 1e-6)

def scale(x):
    return ((x-mean)/std).astype(np.float32)

def windows(x, stride):
    if len(x) < WINDOW:
        raise ValueError("Not enough rows for a window")
    return np.stack([x[i:i+WINDOW] for i in range(0,len(x)-WINDOW+1,stride)])

X_train = windows(scale(train),2)
X_val = windows(scale(val),2)
X_test = windows(scale(test),1)
y_test = windows(labels[7*DAY:].reshape(-1,1),1).max(axis=(1,2))

np.savez_compressed("data/windows.npz",
                    X_train=X_train, X_val=X_val,
                    X_test=X_test, y_test=y_test)

with open("artifacts/scaler.json","w") as f:
    json.dump({"mean":mean.tolist(),"std":std.tolist(),
               "window":WINDOW,"features":4},f,indent=2)

class Autoencoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(128,64),nn.ReLU(),nn.Linear(64,16))
        self.decoder = nn.Sequential(
            nn.Linear(16,64),nn.ReLU(),nn.Linear(64,128))
    def forward(self,x):
        return self.decoder(self.encoder(x.flatten(1))).view(-1,32,4)

model = Autoencoder()
optimizer = torch.optim.Adam(model.parameters(),lr=0.001)
loss_fn = nn.MSELoss()
loader = DataLoader(TensorDataset(torch.from_numpy(X_train)),
                    batch_size=64,shuffle=True,
                    generator=torch.Generator().manual_seed(SEED))

print("Training windows:",X_train.shape)
start = time.time()
for epoch in range(1,16):
    model.train()
    total = 0.0
    for (xb,) in loader:
        optimizer.zero_grad()
        loss = loss_fn(model(xb),xb)
        loss.backward()
        optimizer.step()
        total += loss.item()*len(xb)
    train_loss = total/len(X_train)
    model.eval()
    with torch.no_grad():
        val_loss = loss_fn(model(torch.from_numpy(X_val)),
                           torch.from_numpy(X_val)).item()
    if epoch == 1 or epoch % 5 == 0:
        print(f"Epoch {epoch:02d}/15 train={train_loss:.5f} val={val_loss:.5f}")

def score(x):
    with torch.no_grad():
        reconstructed = model(torch.from_numpy(x)).numpy()
    return ((reconstructed-x)**2).mean(axis=(1,2))

model.eval()
val_scores = score(X_val)
test_scores = score(X_test)
threshold = float(np.percentile(val_scores,99.5))
pred = (test_scores > threshold).astype(int)

tp = int(((pred==1)&(y_test==1)).sum())
fp = int(((pred==1)&(y_test==0)).sum())
fn = int(((pred==0)&(y_test==1)).sum())
tn = int(((pred==0)&(y_test==0)).sum())
precision = tp/max(tp+fp,1)
recall = tp/max(tp+fn,1)
f1 = 2*precision*recall/max(precision+recall,1e-12)

print(f"Threshold={threshold:.6f}")
print(f"TP={tp} FP={fp} FN={fn} TN={tn}")
print(f"Precision={precision:.3f} Recall={recall:.3f} F1={f1:.3f}")

torch.save(model.state_dict(),"artifacts/model.pt")
with open("artifacts/threshold.json","w") as f:
    json.dump({"threshold":threshold,"precision":precision,
               "recall":recall,"f1":f1},f,indent=2)

dummy = torch.zeros(1,32,4)
torch.onnx.export(
    model,dummy,"artifacts/model.onnx",
    input_names=["window"],output_names=["reconstruction"],
    dynamic_axes={"window":{0:"batch"},"reconstruction":{0:"batch"}},
    opset_version=17
)
onnx.checker.check_model(onnx.load("artifacts/model.onnx"))

session = ort.InferenceSession(
    "artifacts/model.onnx",
    providers=["CPUExecutionProvider"])
sample = X_test[:64]
with torch.no_grad():
    expected = model(torch.from_numpy(sample)).numpy()
actual = session.run(None,{"window":sample})[0]
diff = float(np.max(np.abs(expected-actual)))
print(f"ONNX parity max difference={diff:.8f}")
assert diff < 1e-4, "ONNX parity check failed"

np.save("data/sample_window.npy",test[:WINDOW])
print("Pipeline completed in",round(time.time()-start,1),"seconds")
