"""DEC-001 + DEC-002: confirm assets and replay baseline inference.

Run from the repo root (Windows, .venv active):
    python scripts/dec001_asset_check.py

Expects (all git-ignored):
    models/M4_effnet_b0.pt        (from Drive: ConjunctivaGuard/poc_outputs)
    models/M2_eyelid_linknet.pt   (from Drive: ConjunctivaGuard/poc_outputs)
    data/D01_Ghana.zip            (from Drive: ConjunctivaGuard_data)

Writes:
    results/dec001_asset_manifest.json
    results/dec002_baseline_replay.csv
    results/dec001_002_log.txt
"""
import hashlib, json, os, platform, sys, zipfile, glob, datetime
import numpy as np
import pandas as pd
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS = os.path.join(ROOT, "models")
DATA = os.path.join(ROOT, "data")
RES = os.path.join(ROOT, "results")
os.makedirs(RES, exist_ok=True)
LOG = []


def log(msg):
    print(msg)
    LOG.append(msg)


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# ---------------------------------------------------------------- assets
assets = {
    "M4_effnet_b0.pt": os.path.join(MODELS, "M4_effnet_b0.pt"),
    "M2_eyelid_linknet.pt": os.path.join(MODELS, "M2_eyelid_linknet.pt"),
    "D01_Ghana.zip": os.path.join(DATA, "D01_Ghana.zip"),
}
manifest = {"created": datetime.datetime.now().isoformat(timespec="seconds"), "assets": {}}
missing = []
for name, path in assets.items():
    if os.path.exists(path):
        manifest["assets"][name] = {"path": os.path.relpath(path, ROOT),
                                    "bytes": os.path.getsize(path), "sha256": sha256(path)}
        log(f"[OK]   {name}  {manifest['assets'][name]['bytes']} bytes  sha256={manifest['assets'][name]['sha256'][:16]}...")
    else:
        missing.append(name)
        log(f"[MISSING] {name}  expected at {os.path.relpath(path, ROOT)}")

# ---------------------------------------------------------------- environment
import torch, torchvision
try:
    import segmentation_models_pytorch as smp
    smp_ver = smp.__version__
except Exception as e:  # noqa: BLE001
    smp, smp_ver = None, f"not available ({e})"
manifest["environment"] = {
    "python": sys.version.split()[0], "platform": platform.platform(),
    "torch": torch.__version__, "torchvision": torchvision.__version__,
    "segmentation_models_pytorch": smp_ver, "numpy": np.__version__, "pandas": pd.__version__,
    "cuda_available": torch.cuda.is_available(), "device_used": "cpu",
}
log("Environment: " + json.dumps(manifest["environment"]))

# ---------------------------------------------------------------- load models (strict)
from torchvision.models import efficientnet_b0
import torch.nn as nn

checks = {}
if "M4_effnet_b0.pt" not in missing:
    m4 = efficientnet_b0(weights=None)
    m4.classifier[1] = nn.Linear(m4.classifier[1].in_features, 1)
    m4.load_state_dict(torch.load(assets["M4_effnet_b0.pt"], map_location="cpu"), strict=True)
    m4.eval()
    with torch.no_grad():
        out = torch.sigmoid(m4(torch.zeros(1, 3, 224, 224))).item()
    checks["M4_load_strict"] = True
    checks["M4_dummy_forward_finite"] = bool(np.isfinite(out))
    log(f"[OK]   M4 EfficientNet-B0 loaded strictly; dummy p={out:.4f}")
else:
    m4 = None

if "M2_eyelid_linknet.pt" not in missing and smp is not None:
    m2 = smp.Linknet("resnet34", encoder_weights=None, classes=1)
    m2.load_state_dict(torch.load(assets["M2_eyelid_linknet.pt"], map_location="cpu"), strict=True)
    m2.eval()
    with torch.no_grad():
        o = torch.sigmoid(m2(torch.zeros(1, 3, 384, 288)))
    checks["M2_load_strict"] = True
    checks["M2_dummy_forward_shape"] = list(o.shape)
    checks["M2_dummy_forward_finite"] = bool(torch.isfinite(o).all())
    log(f"[OK]   M2 LinkNet-ResNet34 loaded strictly; output shape {list(o.shape)}")
manifest["load_checks"] = checks

# ---------------------------------------------------------------- DEC-002 replay
# Exact PoC transform (notebook 05): RGBA -> black background -> pad to square -> 224 bilinear -> ImageNet norm.
SIZE = 224
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)
THR = json.load(open(os.path.join(ROOT, "poc", "results", "M4_results.json")))["threshold_from_val"]


def to_input(path):
    im = np.asarray(Image.open(path).convert("RGBA"))
    rgb = im[..., :3].copy(); rgb[im[..., 3] == 0] = 0
    h, w = rgb.shape[:2]; s = max(h, w)
    sq = np.zeros((s, s, 3), np.uint8)
    sq[(s - h) // 2:(s - h) // 2 + h, (s - w) // 2:(s - w) // 2 + w] = rgb
    return np.asarray(Image.fromarray(sq).resize((SIZE, SIZE), Image.BILINEAR))


replay = None
if m4 is not None and "D01_Ghana.zip" not in missing:
    d01_dir = os.path.join(DATA, "D01")
    if not os.path.isdir(d01_dir):
        with zipfile.ZipFile(assets["D01_Ghana.zip"]) as zf:
            zf.extractall(d01_dir)
    index = {os.path.basename(p): p for p in glob.glob(os.path.join(d01_dir, "**", "*.png"), recursive=True)}
    pred = pd.read_csv(os.path.join(ROOT, "poc", "results", "M4_predictions.csv"))
    clean = pred[pred.damage == "none"].copy()
    clean["local_path"] = clean.file.map(index)
    found = clean.dropna(subset=["local_path"]).reset_index(drop=True)
    log(f"Clean val/test rows: {len(clean)} | found locally: {len(found)}")
    X = np.stack([to_input(p) for p in found.local_path]).astype(np.float32) / 255.0
    X = ((X - MEAN) / STD).transpose(0, 3, 1, 2)
    ps = []
    with torch.no_grad():
        for i in range(0, len(X), 32):
            ps.append(torch.sigmoid(m4(torch.from_numpy(X[i:i + 32].copy()))).numpy()[:, 0])
    found["p_replay"] = np.concatenate(ps)
    found["abs_diff"] = (found.p_replay - found.p).abs()
    found["same_answer"] = (found.p_replay >= THR) == (found.p >= THR)
    found[["file", "split", "label", "p", "p_replay", "abs_diff", "same_answer"]].to_csv(
        os.path.join(RES, "dec002_baseline_replay.csv"), index=False)
    replay = {"rows": int(len(found)), "threshold": THR,
              "all_finite": bool(np.isfinite(found.p_replay).all()),
              "max_abs_diff_vs_poc": float(found.abs_diff.max()),
              "mean_abs_diff_vs_poc": float(found.abs_diff.mean()),
              "answer_agreement": float(found.same_answer.mean())}
    log("DEC-002 replay: " + json.dumps(replay))
manifest["dec002_replay"] = replay

# ---------------------------------------------------------------- decision
ok = (not missing and checks.get("M4_load_strict") and checks.get("M2_load_strict")
      and replay is not None and replay["all_finite"] and replay["answer_agreement"] >= 0.95)
manifest["gate"] = "PASS: assets recovered, image-level work may proceed" if ok else \
    f"BLOCKED: missing={missing} checks={checks} replay={'none' if replay is None else 'see above'}"
log("GATE: " + manifest["gate"])

json.dump(manifest, open(os.path.join(RES, "dec001_asset_manifest.json"), "w"), indent=1)
open(os.path.join(RES, "dec001_002_log.txt"), "w", encoding="utf-8").write("\n".join(LOG) + "\n")
