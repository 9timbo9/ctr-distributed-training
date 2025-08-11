import sys, os, torch, joblib, numpy as np
from fastapi import FastAPI
from pydantic import BaseModel
from typing import Dict

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from Model.ctr_model import WideAndDeep

label_encoders, scaler, CAT_COLS, NUM_COLS = joblib.load("artifacts.pkl")

embedding_sizes = [
    (len(enc.classes_), min(50, len(enc.classes_) // 2 or 1))
    for enc in label_encoders.values()
]
num_numerical = len(NUM_COLS)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = WideAndDeep(embedding_sizes, num_numerical).to(device)
model.load_state_dict(torch.load("best_model.pt", map_location=device))
model.eval()

# maps for fast lookup; unknowns -> 0
cat_maps = {col: {cls: i for i, cls in enumerate(enc.classes_)}
            for col, enc in label_encoders.items()}
def enc_cat(col, v): return cat_maps[col].get(str(v), 0)

class PredictReq(BaseModel):
    features: Dict[str, object]

app = FastAPI()

@app.get("/health")
def health(): return {"ok": True}

@torch.no_grad()
@app.post("/predict")
def predict(req: PredictReq):
    x_cat_list = [enc_cat(col, req.features.get(col)) for col in CAT_COLS]
    x_cat = torch.tensor([x_cat_list], dtype=torch.long, device=device)

    num_vals = [[float(req.features.get(col, 0.0)) for col in NUM_COLS]]
    x_num_np = scaler.transform(np.array(num_vals))
    x_num = torch.tensor(x_num_np, dtype=torch.float32, device=device)

    ctr = model(x_cat, x_num).item()
    return {"ctr": ctr}
