"""Fix to the gap statistic in 15_group_count_penalty.py: score every method's
dispersion under D_s^k(w) instead of each method's own native representation.

The author's objection to the original gap panel was correct and confirmed
numerically: k-means on RAW glucose curves scored gap=2.36 at g=7, but the
SAME algorithm on the WAVEFORM representation scored gap=1.04 -- a >2x drop
from changing only the representation, nothing about cluster quality. That's
because 42_'s gap statistic drew each method's null reference, and measured
its dispersion, in that method's OWN space (raw curves for k-means raw,
first differences for k-means differences, etc.), so methods that keep
level information get an easy null to beat (level separates the clinical
classes on its own) while shape-only methods do not. It was not a fair
comparison across methods.

This script keeps every method's CLUSTERING exactly as before (each method
still fits in its own native representation -- that's what makes it "that
method"), but rescoes both the real partition's dispersion AND every
reference replicate's dispersion using the SAME distance, D_s^k(w), via the
precomputed pairwise-distance pooled-dispersion identity already used for
the silhouette_Dsk/pseudoF_Dsk panels. This directly answers "does the
partition look tight under the metric that actually reads trends" for every
method on equal terms, rather than letting each method pick the yardstick
it's already good at.

Reference generation is also unified for internal consistency: B_GAP=8
synthetic RAW-curve datasets are drawn once per variable (uniform over each
timepoint's observed range), and z-scored/differences/waveform versions are
DERIVED from those same synthetic raw curves (exactly how the real
representations are derived from G), rather than drawn independently per
representation as 42_ did. A single D_s^k(w) reference distance matrix per
replicate is computed once and reused across every method and every g.

"Ours" (STSC waveform types) has no native reference-fitting procedure (g is
an emergent output of the resolution, not an input), so its reference
dispersion continues to use k-medoids on the shared D_s^k(w) reference
matrices as a stand-in, same convention as 42_/the original ours-point
computation -- now just drawing from the SAME shared references as every
other method instead of its own separate draw.

Writes:
    results/group_count_sweep_{VAR}_full.csv  -- gap/gap_sk columns REPLACED
        with the D_s^k(w)-scored version; old (native-representation) values
        kept alongside as gap_native/gap_native_sk for the record.
    results/group_count_ours_point.json -- gap/gap_sk updated the same way.
    Figures/group_count_penalty_{VAR}.pdf/.png -- replotted.

    python 16_gap_under_our_distance.py
"""
from __future__ import annotations
import os, sys, json, time
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import ROOT, OUT, load_cohort
from stsclust.trends import waveform
from stsclust import sobolev_distance_matrix
from sklearn.cluster import KMeans, AgglomerativeClustering
from sklearn.mixture import GaussianMixture
import importlib
m42 = importlib.import_module("15_group_count_penalty")

FIG = os.path.join(ROOT, "figures")
GRID = m42.GRID
B_GAP = m42.B_GAP
N_INIT_KM = m42.N_INIT_KM
kmed = m42.kmed
precomputed_Wg = m42.precomputed_Wg


def make_specs(G, Gz, Gd, WG):
    return {
        "k-means raw": ("raw", lambda X, g, rs: KMeans(g, n_init=N_INIT_KM, random_state=rs).fit_predict(X)),
        "k-means z-scored": ("z", lambda X, g, rs: KMeans(g, n_init=N_INIT_KM, random_state=rs).fit_predict(X)),
        "k-means differences": ("diff", lambda X, g, rs: KMeans(g, n_init=N_INIT_KM, random_state=rs).fit_predict(X)),
        "k-means waveform": ("wave", lambda X, g, rs: KMeans(g, n_init=N_INIT_KM, random_state=rs).fit_predict(X)),
        "GMM waveform": ("wave", lambda X, g, rs: GaussianMixture(g, random_state=rs, n_init=3).fit(X).predict(X)),
        "Ward waveform": ("wave", lambda X, g, rs: AgglomerativeClustering(g).fit_predict(X)),
        "k-medoids D_s(w)": ("precomputed", None),
    }


def gen_reference_set(G, b):
    """One synthetic reference replicate: raw curves drawn uniform per-timepoint
    over G's observed range, with z/diff/waveform representations DERIVED from
    that same synthetic raw curve (internal consistency), plus its own D_s^k(w)."""
    rng = np.random.default_rng(5000 + b)
    lo, hi = G.min(0), G.max(0)
    Graw = rng.uniform(lo, hi, size=G.shape)
    Gz = (Graw - Graw.mean(1, keepdims=True)) / np.maximum(Graw.std(1, keepdims=True), 1e-9)
    Gd = np.diff(Graw, 1)
    WGr = waveform(Graw)
    DWr = sobolev_distance_matrix(WGr, k=1, dt=30.0)
    return dict(raw=Graw, z=Gz, diff=Gd, wave=WGr, D=DWr)


def run_variable(VAR, G):
    N = len(G)
    Gz = (G - G.mean(1, keepdims=True)) / np.maximum(G.std(1, keepdims=True), 1e-9)
    Gd = np.diff(G, 1)
    WG = waveform(G)
    DW = sobolev_distance_matrix(WG, k=1, dt=30.0)
    full = np.arange(N)
    specs = make_specs(G, Gz, Gd, WG)
    reprs = {"raw": G, "z": Gz, "diff": Gd, "wave": WG}

    t0 = time.time()
    refs = [gen_reference_set(G, b) for b in range(B_GAP)]
    print(f"  {VAR}: {B_GAP} shared reference replicates built ({time.time()-t0:.0f}s)", file=sys.stderr)

    rows = []
    for name, (kind, fit) in specs.items():
        for g in GRID:
            if kind == "precomputed":
                lab = kmed(DW, g, np.random.default_rng(0))
            else:
                lab = fit(reprs[kind], g, 0)
            w_real = precomputed_Wg(DW, lab)

            logs = []
            for b, ref in enumerate(refs):
                if kind == "precomputed":
                    lab_ref = kmed(ref["D"], g, np.random.default_rng(300 + b))
                else:
                    lab_ref = fit(ref[kind], g, 200 + b)
                w_ref = precomputed_Wg(ref["D"], lab_ref)
                if w_ref > 0:
                    logs.append(np.log(w_ref))
            if logs and w_real > 0:
                logs_a = np.array(logs)
                gap = float(logs_a.mean() - np.log(w_real))
                sk = float(logs_a.std() * np.sqrt(1 + 1 / B_GAP))
            else:
                gap, sk = None, None
            rows.append(dict(variable=VAR, method=name, g_requested=g,
                              gap_Dsk=round(gap, 4) if gap is not None else None,
                              gap_Dsk_sk=round(sk, 4) if sk is not None else None))
        print(f"  {VAR} / {name}: done ({time.time()-t0:.0f}s elapsed)", file=sys.stderr)

    # "ours": real STSC waveform-types labels, reference dispersion via the SAME shared refs
    d = json.load(open(os.path.join(OUT, f"waveform_types_{VAR}.json")))
    r = [x for x in d if x["k"] == 1 and x["eps"] == 0.1 and x["seed"] == 0][0]
    lab_ours = np.array(r["labels"]); g_ours = len(r["types"])
    w_real_ours = precomputed_Wg(DW, lab_ours)
    logs = []
    for b, ref in enumerate(refs):
        lab_ref = kmed(ref["D"], g_ours, np.random.default_rng(300 + b))
        w_ref = precomputed_Wg(ref["D"], lab_ref)
        if w_ref > 0:
            logs.append(np.log(w_ref))
    logs_a = np.array(logs)
    gap_ours = float(logs_a.mean() - np.log(w_real_ours))
    sk_ours = float(logs_a.std() * np.sqrt(1 + 1 / B_GAP))
    return rows, dict(g_ours=int(g_ours), gap=round(gap_ours, 4), gap_sk=round(sk_ours, 4))


def main():
    G, I, _ = load_cohort()
    # was hardcoded {"G": 7, "I": 8} -- the same class of bug as the "ours" marker itself:
    # this sets the dashed line and the marker's X POSITION, so a refresh that changes the
    # type count would move the curves and leave the marker at 7/8. Read it from the JSON.
    _op = os.path.join(OUT, "group_count_ours_point.json")
    if not os.path.exists(_op):
        raise SystemExit("results/group_count_ours_point.json is missing -- run 13_ours_reference_point.py first.")
    ours_g = {v: d["g_ours"] for v, d in json.load(open(_op)).items() if not v.startswith("_")}
    ours_all = json.load(open(os.path.join(OUT, "group_count_ours_point.json")))
    for VAR, X in (("G", G), ("I", I)):
        print(f"=== gap under D_s^k(w): {VAR} ===", file=sys.stderr)
        rows, ours_upd = run_variable(VAR, X)
        dnew = pd.DataFrame(rows)

        path = os.path.join(OUT, f"group_count_sweep_{VAR}_full.csv")
        dfull = pd.read_csv(path)
        if "gap_native" not in dfull.columns:
            dfull = dfull.rename(columns={"gap": "gap_native", "gap_sk": "gap_native_sk"})
        dfull = dfull.drop(columns=[c for c in ("gap_Dsk", "gap_Dsk_sk") if c in dfull.columns])
        dfull = dfull.merge(dnew, on=["variable", "method", "g_requested"], how="left")
        dfull.to_csv(path, index=False)

        # gap_native/gap_native_sk used to be promoted here and carried forever. Nothing ever
        # plotted them, no script recomputes a native-representation gap for ours, and after a
        # data refresh they were simply old-cohort numbers sitting in a results file. Dropped
        # rather than carried: a fossil nobody reads is a trap, not provenance.
        ours_all[VAR].pop("gap_native", None)
        ours_all[VAR].pop("gap_native_sk", None)
        ours_all[VAR]["gap"] = ours_upd["gap"]
        ours_all[VAR]["gap_sk"] = ours_upd["gap_sk"]
        print(f"wrote {path}; ours[{VAR}] gap (D_s^k(w)) = {ours_upd['gap']:.4f}")

    with open(os.path.join(OUT, "group_count_ours_point.json"), "w") as f:
        json.dump(ours_all, f, indent=2)

    for VAR in ("G", "I"):
        df = pd.read_csv(os.path.join(OUT, f"group_count_sweep_{VAR}_full.csv"))
        df2 = df.rename(columns={"gap": "gap_native_tmp", "gap_native": "gap", "gap_native_sk_tmp": "x"}) \
            if False else df.copy()
        df2["gap"] = df2["gap_Dsk"]; df2["gap_sk"] = df2["gap_Dsk_sk"]
        m42.plot_variable(VAR, df2, os.path.join(FIG, f"group_count_penalty_{VAR}"), ours_g[VAR], ours_all[VAR])
        print(f"replotted Figures/group_count_penalty_{VAR}.pdf/.png with gap under D_s^k(w)")


if __name__ == "__main__":
    main()

