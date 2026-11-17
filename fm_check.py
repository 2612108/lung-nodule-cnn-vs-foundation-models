"""(1) fp16 vs fp32 FMCIB features on a subset; (2) nested choice of C (inner participant-level CV) for an honest probe AUC."""
import numpy as np, torch, json
from fm_pilot import patch, folds, H, EXP, CSV
from monai.networks.nets import resnet50 as resnet50_monai
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import roc_auc_score
import pandas as pd

df = pd.read_csv(CSV); ids = df.AnnotationID.tolist()[:128]
X = np.stack([patch(a) for a in ids]).astype(np.float32)
m = resnet50_monai(pretrained=False, n_input_channels=1, widen_factor=2, conv1_t_stride=2, feed_forward=False)
m.load_state_dict(torch.load(f"{H}/weights/fmcib.torch", map_location="cpu")["trunk_state_dict"]); m = m.cuda().eval()
b = torch.from_numpy(X.transpose(0, 3, 2, 1).copy())[:, None]
with torch.no_grad():
    f32 = torch.cat([m(b[i:i+8].cuda()).cpu() for i in range(0, 128, 8)]).numpy()
    mh = m.half(); f16 = torch.cat([mh(b[i:i+8].cuda().half()).float().cpu() for i in range(0, 128, 8)]).numpy()
cos = (f32 * f16).sum(1) / np.linalg.norm(f32, axis=1) / np.linalg.norm(f16, axis=1)
F = np.load(f"{H}/feats/fmcib_luna25.npy")[:128]
cos_saved = (f32 * F).sum(1) / np.linalg.norm(f32, axis=1) / np.linalg.norm(F, axis=1)
print(f"fp16 vs fp32 cosine min {cos.min():.5f} mean {cos.mean():.5f}; saved vs fp32 mean {cos_saved.mean():.5f}")

F = np.load(f"{H}/feats/fmcib_luna25.npy")
mt = np.load(f"{EXP}/luna25_meta.npz", allow_pickle=True); y = mt["label"].astype(int); pid = mt["pid"]
fo = folds(pid); Cs = [1e-4, 3e-4, 1e-3, 3e-3, 1e-2]
fit = lambda C, a, b_: make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=3000, class_weight="balanced")).fit(F[a], y[a]).predict_proba(F[b_])[:, 1]
oof = np.zeros(len(y)); chosen = []
for k in range(5):
    tr = np.where(fo != k)[0]; inner = folds(pid[tr], 4); best = None
    for C in Cs:
        p = np.zeros(len(tr))
        for j in range(4): p[inner == j] = fit(C, tr[inner != j], tr[inner == j])
        s = roc_auc_score(y[tr], p); best = max(best or (s, C), (s, C))
    chosen.append(best[1]); oof[fo == k] = fit(best[1], tr, np.where(fo == k)[0])
res = {"nested_auc": roc_auc_score(y, oof), "chosen_C": chosen, "fp16_fp32_cos_mean": float(cos.mean())}
np.save(f"{H}/feats/fmcib_oof_nested.npy", oof); print(res); json.dump(res, open(f"{H}/check_results.json", "w"), indent=1)
