import json,time
import numpy as np
import torch,requests
from torch import nn

class AE(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder=nn.Sequential(nn.Linear(128,64),nn.ReLU(),nn.Linear(64,16))
        self.decoder=nn.Sequential(nn.Linear(16,64),nn.ReLU(),nn.Linear(64,128))
    def forward(self,x):
        return self.decoder(self.encoder(x.flatten(1))).view(-1,32,4)

d=np.load("data/windows.npz")
X,y=d["X_test"],d["y_test"]
raw=np.loadtxt("data/telemetry.csv",delimiter=",",skiprows=1,dtype=np.float32)[10080:]
W=np.stack([raw[i:i+32] for i in range(len(raw)-31)])
assert X.shape==(10049,32,4) and W.shape==(10049,32,4), (X.shape,W.shape)
m=AE()
m.load_state_dict(torch.load("artifacts/model.pt",map_location="cpu",weights_only=True))
m.eval()
with torch.no_grad():
    off=((m(torch.from_numpy(X)).numpy()-X)**2).mean(axis=(1,2))
threshold=json.load(open("artifacts/threshold.json"))["threshold"]
s=requests.Session()
scores=[]
t=time.time()
for i,w in enumerate(W,1):
    r=s.post("http://127.0.0.1:8001/score",json={"window":w.tolist()},timeout=30)
    r.raise_for_status()
    scores.append(r.json()["anomaly_score"])
    if i%1000==0: print("Replayed",i,flush=True)
scores=np.asarray(scores)
diff=np.abs(scores-off)
agree=int(((scores>threshold)==(off>threshold)).sum())
ok=len(scores)==10049 and diff.max()<1e-3 and agree/len(scores)>=.999
result={"windows":len(scores),"max_score_difference":float(diff.max()),
"flag_agreement":agree/len(scores),"parity":bool(ok),
"elapsed_seconds":round(time.time()-t,1)}
print(json.dumps(result,indent=2))
print("PARITY OK" if ok else "PARITY FAILED")
json.dump(result,open("artifacts/skew_replay_results.json","w"),indent=2)
if not ok: raise SystemExit(1)
