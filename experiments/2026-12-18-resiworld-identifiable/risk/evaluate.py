"""Distribution and selective-risk checks for replay forecasts, aggregate outputs only."""
import os
for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[name] = "1"
import argparse
import csv
import time
from pathlib import Path
import numpy as np
from scipy.special import ndtr, ndtri

os.umask(0o077)
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
SEEDS = (1203, 1204, 1205)


def write(out, key, rows):
    with (out / (key + ".csv")).open("w", encoding="utf8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def data(args):
    with np.load(args.events) as panel, np.load(args.sample) as fixed:
        part = panel["part"]
        ii = np.flatnonzero(part == 2)
        np.testing.assert_array_equal(panel["pid"][ii], fixed["p"])
        np.testing.assert_array_equal(panel["y"][ii], fixed["y"])
        idx = ii[fixed["sel"]]
        pid = panel["pid"][idx]
        y = panel["y"][idx, 3:].astype(float) * 15
        historical = panel["x"][idx, -12:, 0].astype(float).std(1) * 15
        assert len(idx) == 22789 and len(np.unique(pid)) == 1707
        assert np.isfinite(y).any(1).all() and np.isfinite(historical).all()

    def grab(folder, keys):
        buf = {k: [] for k in keys}
        for s in SEEDS:
            with np.load(folder / f"pred{s}.npz") as z:
                for key in keys:
                    v = z[key]
                    assert len(v) == len(part)
                    x = v[idx].astype(float)
                    assert np.isfinite(x).all()
                    if key.endswith("mu"):
                        assert x.shape == (len(idx), 4, 8)
                        x = x[:, :, 3:] * 15
                    elif key.endswith("var"):
                        assert x.shape == (len(idx), 8) and x.min() > 0
                        x = x[:, 3:] * 225
                    else:
                        assert x.shape == (len(idx), 4) and x.min() >= 0
                        np.testing.assert_allclose(x.sum(1), 1., atol=2e-5)
                        x /= x.sum(1, keepdims=True)
                    buf[key].append(x)
        return {k: np.stack(a) for k, a in buf.items()}

    now = grab(args.input, ["mu", "var", "rawvar", "adaptive", "prior", "always", "physical"])
    prev = grab(args.previous, ["full_mu", "full_var", "full_w"])
    return pid, y, historical, now, prev


def absolute_normal(d, sd):
    z = d / sd
    return d * (2 * ndtr(z) - 1) + sd * np.sqrt(2 / np.pi) * np.exp(-.5 * z * z)


def crps(y, loc, sd, w):
    """Exact E|X-y| - E|X-X'|/2 for independent copies of the same mixture."""
    score = np.zeros_like(y, dtype=float)
    for j, (m, s, a) in enumerate(zip(loc, sd, w)):
        score += a * (absolute_normal(m-y, s) - a * s / np.sqrt(np.pi))
        for k in range(j):
            score -= a * w[k] * absolute_normal(m-loc[k], np.sqrt(s*s + sd[k]**2))
    assert np.isfinite(score).all() and score.min() >= -1.e-8
    return score


def quantile(p, loc, sd, w):
    """Bracket the mixture quantile by component quantiles and solve its CDF."""
    cut = loc + ndtri(p) * sd
    left, right = cut.min(0), cut.max(0)
    steps = max(1, int(np.ceil(np.log2(max(1., (right-left).max() / 1.e-6)))))
    for _ in range(steps):
        mid = (left + right) * .5
        below = (w * ndtr((mid-loc)/sd)).sum(0) < p
        left, right = np.where(below, mid, left), np.where(below, right, mid)
    assert np.max(right - left) < 1.01e-6
    return (left + right) * .5


def evaluate(y, mu, wt, common, approximation="mixture"):
    """All inputs in centered mmHg. Shapes [seed,origin,path,h], [s,o,p], [s,o,h]."""
    w = wt[..., None]
    seed_mean = (mu * w).sum(2)
    between = ((mu - seed_mean[:, :, None])**2 * w).sum(2)
    mean = seed_mean.mean(0)
    pathvar, seedvar, within = between.mean(0), seed_mean.var(0), common.mean(0)
    total = within + seedvar
    if approximation != "collapsed":
        total = total + pathvar
    # Scores use all five forecast horizons even when follow-up is incomplete.
    select = dict(total=np.sqrt(total).mean(1), path=np.sqrt(pathvar).mean(1),
                  within=np.sqrt(within).mean(1), seed=np.sqrt(seedvar).mean(1))
    present = np.isfinite(y)
    row, col = np.nonzero(present)
    count = present.sum(1)

    def average(x):
        return np.bincount(row, weights=x, minlength=len(y)) / count

    if approximation == "mixture":
        loc = mu.transpose(0, 2, 1, 3)[:, :, row, col].reshape(-1, len(row))
        sd = np.repeat(np.sqrt(common[:, row, col]), mu.shape[2], axis=0)
        mass = wt.transpose(0, 2, 1)[:, :, row].reshape(-1, len(row)) / len(mu)
    else:
        assert approximation in ("collapsed", "moment")
        loc = seed_mean[:, row, col]
        sd = np.sqrt((common + (between if approximation == "moment" else 0))[:, row, col])
        mass = np.full_like(sd, 1. / len(mu))
    np.testing.assert_allclose(mass.sum(0), 1., atol=1e-12)
    np.testing.assert_allclose((mass * loc).sum(0), mean[present], atol=1e-10)
    np.testing.assert_allclose((mass * (sd**2 + (loc-mean[present])**2)).sum(0),
                               total[present], atol=1e-9)
    truth = y[present]
    lo, hi = [quantile(q, loc, sd, mass) for q in (.05, .95)]
    width = hi-lo
    is90 = width + 20. * (np.maximum(lo-truth, 0) + np.maximum(truth-hi, 0))
    stats = dict(mae=average(np.abs(mean[present]-truth)),
                 crps=average(crps(truth, loc, sd, mass)),
                 cover90=average((lo <= truth) & (truth <= hi)),
                 width90=average(width), is90=average(is90),
                 sd_total=select["total"], sd_within=select["within"], sd_seed=select["seed"],
                 path_share=(pathvar / total).mean(1) if approximation != "collapsed" else np.zeros(len(y)))
    return stats, select


class Paired:
    """Resample patients, keeping the same sampled patients across all arms."""
    def __init__(self, pid, reps):
        _, self.g, cnt = np.unique(pid, return_inverse=True, return_counts=True)
        self.w = 1. / cnt[self.g]
        self.n = len(cnt)
        self.ties = np.random.default_rng(27).random(len(pid))
        self.boot = np.random.default_rng(411).multinomial(self.n, np.full(self.n, 1/self.n), reps).astype(float)
        self.meta = dict(patients=self.n, origins=len(pid), reps=reps)

    def full(self, x):
        z = np.bincount(self.g, weights=self.w*x) / self.n
        return z.sum(), self.boot @ z

    def choose(self, risk, err):
        # Retain exactly half of the original patient-weighted mass. Refit the
        # boundary in each bootstrap, resumming only a band around the median.
        ix = np.lexsort((self.ties, risk))
        g, w, e = self.g[ix], self.w[ix], err[ix]
        c, target = w.cumsum(), self.n / 2
        kept = np.minimum(w, np.maximum(target-c+w, 0))
        np.testing.assert_allclose(kept.sum(), target)
        radius = 2.5 * np.sqrt(self.n)
        while True:
            a = np.searchsorted(c, target-radius)
            b = min(len(g), np.searchsorted(c, target+radius)+1)
            before = self.boot @ np.bincount(g[:a], weights=w[:a], minlength=self.n)
            end = self.boot @ np.bincount(g[:b], weights=w[:b], minlength=self.n)
            if before.max() <= target + 1e-9 and end.min() >= target - 1e-9:
                break
            radius *= 2
        prefix = self.boot @ np.bincount(g[:a], weights=(w*e)[:a], minlength=self.n)
        samples = np.empty(len(self.boot))
        for j in range(0, len(samples), 64):
            sl = slice(j, j+64)
            mass = self.boot[sl][:, g[a:b]] * w[a:b]
            use = np.minimum(mass, np.maximum(target-before[sl, None]-mass.cumsum(1)+mass, 0))
            np.testing.assert_allclose(before[sl] + use.sum(1), target, atol=1e-7)
            samples[sl] = (prefix[sl] + use @ e[a:b]) / target
        return (kept @ e / target, samples), np.bincount(ix, weights=kept)


def interval(v):
    return dict(zip(("lo", "hi"), np.quantile(v, [.025, .975])))


def main(args):
    start = time.perf_counter()
    args.output.mkdir(parents=True, exist_ok=True)
    pid, y, hist, now, prev = data(args)
    test = Paired(pid, args.reps)
    values, selection, masks = {}, {}, {}
    stats, pairs, cuts, selected = [], [], [], []
    print("panel", len(pid), test.n, int(np.isfinite(y).sum()), flush=True)
    variants = ["adaptive", "collapsed", "moment", "prior", "always", "physical",
                "rawvar", "rawvar_collapsed", "previous_full", "previous_collapsed"]
    for model in variants:
        if model.startswith("previous"):
            mu, w, var = (prev[k] for k in ("full_mu", "full_w", "full_var"))
        else:
            mu = now["mu"]
            w = now[model] if model in ("prior", "always", "physical") else now["adaptive"]
            var = now["rawvar" if model.startswith("rawvar") else "var"]
        mode = "collapsed" if model.endswith("collapsed") else ("moment" if model == "moment" else "mixture")
        metrics, rules = evaluate(y, mu, w, var, mode)
        values[model] = {k: test.full(v) for k, v in metrics.items()}
        for k, (value, draws) in values[model].items():
            stats.append(dict(**test.meta, model=model, metric=k, value=value, **interval(draws)))
        if model == "adaptive":
            rules["map_sd"] = hist
        elif model == "moment":
            np.testing.assert_allclose(metrics["mae"], base, atol=1e-10)
            rules = {}
        else:
            rules = dict(total=rules["total"])
        if model == "adaptive":
            base = metrics["mae"]
        if model in ("collapsed", "rawvar", "rawvar_collapsed"):
            np.testing.assert_allclose(metrics["mae"], base, atol=1e-10)
        for rule, risk in rules.items():
            key = model + "_" + rule
            estimate, keep = test.choose(risk, metrics["mae"])
            selection[key], masks[key] = estimate, keep
            chosen = keep > 1e-10
            cuts.append(dict(**test.meta, model=model, rule=rule, coverage=.5, mae=estimate[0],
                             **interval(estimate[1]), kept_origins=int(chosen.sum()),
                             kept_patients=len(np.unique(pid[chosen]))))
        print(model, "CRPS", round(values[model]["crps"][0], 7),
              "seconds", round(time.perf_counter()-start, 1), flush=True)
    np.testing.assert_allclose(values["previous_full"]["mae"][0], 8.055464, atol=2e-5)
    for primary, refs in [("adaptive", variants[1:]), ("rawvar", ["rawvar_collapsed"]),
                          ("previous_full", ["previous_collapsed"]), ("moment", ["collapsed"])]:
        for ref in refs:
            for k in ("mae", "crps", "cover90", "width90", "is90"):
                a, x = values[primary][k]
                b, z = values[ref][k]
                pairs.append(dict(**test.meta, model=primary, ref=ref, metric=k,
                                  delta=a-b, **interval(x-z)))
    for key in ["adaptive_total", "adaptive_path", "rawvar_total", "previous_full_total"]:
        refs = ([k for k in selection if k != key] if key.startswith("adaptive")
                else ["rawvar_collapsed_total" if key.startswith("rawvar") else "previous_collapsed_total"])
        a, x = selection[key]
        for ref in refs:
            b, z = selection[ref]
            changed = .5 * np.abs(masks[key]-masks[ref]).sum() / test.n
            selected.append(dict(**test.meta, rule=key, ref=ref, delta=a-b,
                                 **interval(x-z), changed_fraction=changed))
    write(args.output, "distribution", stats)
    write(args.output, "paired", pairs)
    write(args.output, "selection", cuts)
    write(args.output, "selection_paired", selected)
    print("completed", round(time.perf_counter()-start, 1), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--events", type=Path, default=ROOT/"resiworld_paths_20261218/clinical/private/events.npz")
    p.add_argument("--sample", type=Path)
    p.add_argument("--input", type=Path, default=HERE.parent/"private")
    p.add_argument("--previous", type=Path, default=ROOT/"resiworld_evidence_20261218/private")
    p.add_argument("--output", type=Path, default=HERE)
    p.add_argument("--reps", type=int, default=2000)
    args = p.parse_args()
    if args.sample is None:
        (args.sample,) = ROOT.glob("resiworld_replay_clinical*/PRIVATE/sample.npz")
    main(args)
