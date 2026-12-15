"""Write a SYNTHETIC data/cleaned_data.npz so that every script runs end to end.

The clinical cohort of the paper cannot be shared. This generator draws paired
glucose and insulin curves as post-perturbation excursions (a gamma-like rise
and return toward a basal level, with an optional second phase), on the OGTT
grid t = 0, 30, 60, 90, 120 min, with levels and amplitudes in the range of the
real test, and labels each subject with the same clinical criterion as the
paper (common.clinically_normal). Nothing in it is patient data, and the
numbers it produces are NOT the numbers of the paper; they only exercise the
code. 

The generated synthetic cohort allows the complete computational workflow
to be executed and tested without access to private clinical data.

Reproducing the exact numerical results reported in the manuscript
requires the original clinical cohort, which is not publicly distributed.


    python data/make_sample_data.py [--N 600] [--seed 0]

Format of cleaned_data.npz (what analysis/common.load_cohort reads):
    G               float (N, 5)   glycemia   in mg/dL at 0, 30, 60, 90, 120 min
    I               float (N, 5)   insulinemia in uU/mL at the same times
    normal_primary  bool  (N,)     clinical normality by the criterion of the paper
    t               float (5,)     the grid, minutes
    normal_strict, kept_idx, sex, age, year, reg_id   optional; not read by the scripts of the paper
"""
from __future__ import annotations
import argparse, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "analysis"))
from common import clinically_normal  # noqa: E402

T = np.array([0.0, 30.0, 60.0, 90.0, 120.0])


def excursion(t, tp, a, beta, tp2, b):
    f = (t / tp) ** a * np.exp(a * (1 - t / tp))
    if beta > 0:
        f = f + beta * (t / tp2) ** b * np.exp(b * (1 - t / tp2))
    return f


def curves(N, rng, x0_lo, x0_hi, A_lo, A_hi, tp_lo, tp_hi, cv):
    late = rng.uniform(size=N) < 0.12
    tp = np.where(late, rng.uniform(100.0, 170.0, N), rng.uniform(tp_lo, tp_hi, N))
    a = rng.uniform(1.0, 2.5, N)
    beta = np.where(rng.uniform(size=N) < 0.55, rng.uniform(0.3, 1.2, N), 0.0)
    tp2 = np.maximum(tp + 25.0, rng.uniform(70.0, 135.0, N))
    b = rng.uniform(4.0, 14.0, N)
    F = np.stack([excursion(T, tp[i], a[i], beta[i], tp2[i], b[i]) for i in range(N)])
    F = F / np.abs(F).max(1, keepdims=True)
    x0 = np.exp(rng.uniform(np.log(x0_lo), np.log(x0_hi), N))
    A = np.exp(rng.uniform(np.log(A_lo), np.log(A_hi), N))
    X = x0[:, None] + A[:, None] * F
    X = X * (1 + cv * rng.normal(size=X.shape))          # measurement noise, proportional
    return np.round(np.maximum(X, 1.0), 1)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--N", type=int, default=600); ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    G = curves(a.N, rng, 72, 118, 15, 120, 15, 95, 0.03)
    I = curves(a.N, rng, 2, 22, 12, 180, 20, 100, 0.08)
    normal = clinically_normal(G, I)
    out = os.path.join(HERE, "cleaned_data.npz")
    np.savez(out, G=G, I=I, normal_primary=normal, t=T, reg_id=np.arange(1, a.N + 1))
    print(f"wrote {out}: N={a.N}, {normal.sum()} clinically normal ({100*normal.mean():.1f}%)")
    print("SYNTHETIC data: the numbers it produces are not those of the paper.")


if __name__ == "__main__":
    main()
