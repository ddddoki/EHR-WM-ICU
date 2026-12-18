"""Paired positive controls for the clinical weak label. No gates fitted.

The R-grid simulator and the production clinical mismatch function are imported
unchanged. Each of 8192 independent pairs shares timing, all non-feedback
parameters, plan, noise and sampling mask. Intervals cover Monte Carlo sampling
conditional on this grid. No patient-level or synthetic examples are exported.
"""
import csv
import os
import sys
from pathlib import Path

import numpy as np
import torch as t

HOME = Path(__file__).resolve().parent
ROOT = Path(os.environ.get("RESIWORLD_ROOT", HOME.parent))
sys.path[:0] = [str(ROOT / f"resiworld_{p}_20261218") for p in ("clinical_gate", "paths")]
import clinical_gate as cg
from scenarios import U, bank

N = 8192
SEED = 1812117
TIMINGS = ("old", "recent")


def concordance(s):
    """P(score+ > score-) with 1/2 credit for ties and paired influences."""
    a, b = np.asarray(s, dtype=float)
    assert a.shape == b.shape == (N,) and np.all(np.isfinite(s))
    def cdf(x, ref):
        r = np.sort(ref)
        return (r.searchsorted(x, "left") + r.searchsorted(x, "right")) / (2 * N)
    u, v = 1 - cdf(a, b), cdf(b, a)
    assert abs(u.mean() - v.mean()) < 1.e-9
    auc = u.mean()
    return auc, u + v - 2 * auc


def bounds(value, influence, low=-1):
    half = 1.96 * np.std(influence, ddof=1) / np.sqrt(N)
    return [value, max(low, value - half), min(1., value + half)]


def clinical_design(rng):
    # Draw from training events only. Ignore outcome levels. The archived NE
    # channel is already scaled; never multiply it by ten a second time.
    with np.load(cg.PRE / "events.npz") as z:
        i = z["part"] == 0
        x, a, mask = z["x"][i], z["a"][i, 0, 0], np.isfinite(z["y"][i])
    u = np.clip(x[:, -1, 1], 0., 15.)
    ok = ((x[:, -1, 8] == 0) & (u >= .01) & (np.clip(a, 0., 15.) < u - 1.e-5)
          & (mask.sum(1) >= 3) & mask[:, 3:].any(1))
    j = rng.choice(np.flatnonzero(ok), N)
    noise = cg.arr(cg.history(cg.T(x[j]))[3]).ravel()
    assert np.min(noise * 15.) > 3.99 and np.max(noise * 15.) < 22.01
    return np.log1p(u[j]), noise, mask[j], int(ok.sum())


@t.no_grad()
def run():
    rng = np.random.default_rng(SEED)
    hist, future = [], []
    for timing in TIMINGS:
        _, h, f, p = bank(timing)
        assert f.shape == (128, 87, 8)
        np.testing.assert_array_equal(p[:64, [0,1,2,4,6]], p[64:, [0,1,2,4,6]])
        assert np.all(p[:64, 3] == 0.) and np.all(p[64:, 3] > 0.)
        hist.append(h[:, -1])
        future.append(f)
    hist, future = np.array(hist), np.array(future)
    tm, j = rng.integers(2, size=N), rng.integers(64, size=N)
    a = rng.integers(3, len(U), size=N)  # only one of the 84 observed plans
    ix = j[None] + 64 * np.arange(2)[:, None]
    assert len(np.unique(a)) == 84 and np.all(U[a, 0] < 1.)
    eps = rng.normal(size=(N, 8))
    dense = np.ones_like(eps, dtype=bool)
    sparse = rng.random((N, 8)).argsort(1) < 3
    d, sd, mask, nsrc = clinical_design(rng)
    # In standard runs the simulator unit equals one log-dose unit. For the
    # stress test map baseline dose into log space and use the original
    # associational gain. The old simulator is positively homogeneous.
    scenarios = []
    for sigma in (0., .2, .6):
        for name, m in (("dense", dense), ("sparse", sparse)):
            scenarios.append((name, sigma, np.ones(N), np.ones(N),
                              np.full(N, sigma), m))
    for scale in (0., .5, 1.):
        scenarios.append(("training_mask", scale, d, d * cg.GAIN, scale * sd, mask))
    rows = []
    for setting, level, logdose, amp, noise, keep in scenarios:
        # Expm1 inverts the log1p in clinical_gate.mismatch. Match the
        # simulator's normalized input, avoiding an unintended second log.
        x = np.zeros((N, 1, 9))
        x[:, -1, 1] = np.expm1(logdose)
        plan = np.expm1(logdose[:, None] * U[a])[:, :, None]
        assert np.max(x) <= 15.00001 and np.min(amp) > 0.
        y = future[tm, ix, a] * amp[None, :, None] + eps * noise[:, None]
        y[:, ~keep] = np.nan
        holds = {"known_hold": future[tm, ix, 0],
                 "last_true": np.broadcast_to(hist[tm, ix, None], y.shape)}
        for ref, h in holds.items():
            def twice(z):
                return cg.T(np.concatenate((z, z)))
            actual = cg.T(y.reshape(-1, 8))
            hold = cg.T((h * amp[:, None]).reshape(-1, 8))
            nsc = twice(noise[:, None])
            xx, aa = twice(x), twice(plan)
            score, valid = cg.mismatch(xx, aa, actual, hold, nsc)
            assert valid.all()
            # Positive control observes the same masked residual and plan
            # plus the simulator timing, noise level and distribution. Integrate
            # over every nuisance parameter, never the sampled latent index.
            # At zero noise use a small numerical tolerance in simulation units.
            obs = cg.T((y / amp[:, None] - h)).nan_to_num().double()
            truth = cg.T(future[tm, :, a]).double()
            refbank = future[tm, :, 0] if ref == "known_hold" else hist[tm, :, None]
            sim = truth - cg.T(refbank).double()
            sq = ((obs[:, :, None, :] - sim[None]) ** 2 * cg.T(keep[:, None])).sum(-1)
            den = cg.T(np.maximum(noise / amp, 1.e-4)).double()
            ll = -.5 * sq / den[None, :, None].square()
            lr = t.logsumexp(ll[:, :, 64:], -1) - t.logsumexp(ll[:, :, :64], -1)
            score = cg.arr(score).reshape(2, N)
            auc, infl = concordance(score)
            refauc, refinf = concordance(cg.arr(lr))
            assert 0 <= auc <= 1 and .0 <= refauc <= 1
            if not rows:
                base, baseinf = auc, infl
            if ref == "known_hold":
                trueauc, trueinf = auc, infl
            med = np.median
            rows.append([setting, level, ref, N, N * 2, SEED, nsrc if setting == "training_mask" else 0,
                         keep.sum(1).mean(), med(noise / amp),
                         med(noise * 15) if setting == "training_mask" else "",
                         med(amp * 15) if setting == "training_mask" else "",
                         *score.mean(1), *bounds(auc, infl, 0), *bounds(refauc, refinf, 0),
                         *bounds(refauc - auc, refinf - infl),
                         *bounds(auc - base, infl - baseinf),
                         *bounds(auc - trueauc, infl - trueinf)])
            print(setting, level, ref, round(auc, 4), round(refauc, 4), flush=True)
    path = HOME / "results" / "sim.csv"
    path.parent.mkdir(exist_ok=True)
    with path.open("w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow("setting noise_or_multiplier reference pairs trajectories seed training_pool mean_bins median_noise_over_unit median_noise_mmHg median_unit_mmHg score_passive score_feedback auc lo95 hi95 likelihood_auc likelihood_lo95 likelihood_hi95 likelihood_minus_proxy gap_lo95 gap_hi95 delta_vs_clean_dense delta_lo95 delta_hi95 delta_vs_known_hold hold_lo95 hold_hi95".split())
        w.writerows(rows)
    assert len(rows) == 18


if __name__ == "__main__":
    run()
