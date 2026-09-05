"""Class-conditional check: rerun the waveform-type algorithm inside each clinical
class alone (k=1, eps=0.1, n_min=15, B=50, seed 0) and compare with the pooled
labels. Backs Sec. families. Writes results/classconditional_check.json.
"""
import os, sys, json, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import ROOT  # noqa: E402
from common import load_cohort, clinically_normal
from stsclust.trends import TrendTypeClustering
from sklearn.metrics import adjusted_rand_score as ari
G, I, _ = load_cohort(); normal = clinically_normal(G, I)
wt = json.load(open(os.path.join(ROOT, "results/waveform_types_G.json")))
ref = [r for r in wt if r["k"]==1 and abs(r["eps"]-0.1)<1e-9 and r["seed"]==0][0]
pooled = np.array(ref["labels"])
pooled_trends = [t["trend"] for t in ref["types"]]
out = {"pooled_trends": pooled_trends}
for name, mask in (("normals", normal), ("abnormals", ~normal)):
    m = TrendTypeClustering(k=1, n_min=15, B=50, phi=0.8, dt=30.0, seed=0, normalize=True, eps=0.1).fit(G[mask])
    lab = m.labels_
    trends = ["".join("+" if s>0 else "-" if s<0 else "0" for s in t) for t in m.trends_]
    ok = (lab>=0) & (pooled[mask]>=0)
    out[name] = dict(g=int(m.n_types_), trends=trends,
                     ari_vs_pooled=round(float(ari(pooled[mask][ok], lab[ok])),3),
                     missing_vs_pooled=[t for t in pooled_trends if t not in trends],
                     extra_vs_pooled=[t for t in trends if t not in pooled_trends])
    print(name, out[name], flush=True)
json.dump(out, open(os.path.join(ROOT, "results/classconditional_check.json"), "w"), indent=1)
print("done")

