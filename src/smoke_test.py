"""Quick end-to-end check: load real study -> model forward/backward on the Apple GPU."""
import sys, time
from pathlib import Path
import numpy as np, pandas as pd, torch
sys.path.insert(0, str(Path(__file__).parent))
from dataset import KneeDataset, TARGETS, PROCESSED
from model import KneeModel, masked_bce

device = "mps" if torch.backends.mps.is_available() else "cpu"
print("device:", device)
studies = [p.stem for p in PROCESSED.glob("*.npz")]
df = pd.DataFrame({"StudyInstanceUID": studies, **{t: np.random.randint(0, 2, len(studies)).astype(float) for t in TARGETS}})
df.loc[0, "MCL"] = np.nan  # exercise the label mask
ds = KneeDataset(df, augment=True)
x, y, m = ds[0]; print("sample:", x.shape, y.shape, m.tolist())

model = KneeModel("resnet18").to(device)
opt = torch.optim.AdamW(model.parameters(), lr=1e-4)
xb, yb, mb = x[None].to(device), y[None].to(device), m[None].to(device)
for step in range(3):
    t = time.time()
    logits = model(xb); loss = masked_bce(logits, yb, mb)
    opt.zero_grad(); loss.backward(); opt.step()
    print(f"step {step} loss {loss.item():.4f} logits {logits.shape} {time.time()-t:.2f}s")
