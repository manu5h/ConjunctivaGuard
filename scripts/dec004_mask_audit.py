"""DEC-004 evidence: run the mask reliability gate on every D01 eyelid strip.

Usage (repo root):  python scripts/dec004_mask_audit.py
Needs data/D01 (extracted by scripts/dec001_asset_check.py).
Writes results/dec004_mask_audit.csv and results/dec004_mask_audit_summary.json
"""
import glob, json, os, sys
from collections import Counter

import numpy as np
import pandas as pd
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from conjunctivaguard.mask_check import check_mask, PROFILES  # noqa: E402

files = sorted(glob.glob(os.path.join(ROOT, "data", "D01", "**", "*.png"), recursive=True))
rows = []
for f in files:
    im = np.asarray(Image.open(f).convert("RGBA"))
    r = check_mask(im[..., :3], im[..., 3] > 0, "precut")
    rows.append({"file": os.path.basename(f), "valid": r["valid"], "reason": r["reason"],
                 **{k: r.get(k) for k in ("tissue_px", "area_fraction", "pieces", "largest_share", "usable_share")}})
df = pd.DataFrame(rows)
df.to_csv(os.path.join(ROOT, "results", "dec004_mask_audit.csv"), index=False)
reasons = Counter(str(x).split(" (")[0] for x in df.loc[~df.valid, "reason"])
summary = {"files": int(len(df)), "passed": int(df.valid.sum()),
           "pass_rate": round(float(df.valid.mean()), 4), "reject_reasons": dict(reasons),
           "profile": PROFILES["precut"]}
json.dump(summary, open(os.path.join(ROOT, "results", "dec004_mask_audit_summary.json"), "w"), indent=1)
print(json.dumps(summary, indent=1))
