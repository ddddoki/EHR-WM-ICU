"""Evaluate selective MAP risk at fixed population mass. No outputs below cohort level."""
import argparse
import csv
import os
from pathlib import Path
import time

os.umask(0o077)
for variable in ("MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[variable] = "1"
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
SEEDS = (1203, 1204, 1205)
MODELS = ("adaptive", "full", "original", "gru", "ehr")
PRIMARY = "adaptive_total"


def load(args):
    with np.load(args.frozen / "sample.npz") as z, np.load(args.events) as e:
        valid = z["sel"]
        assert valid.dtype == bool and valid.sum() == 22789
        part = e["part"]
        assert np.bincount(part).tolist() == [43433, 782, 23060]
        held = np.flatnonzero(part == 2)
        xx = e["x"][held]
        y = e["y"][held].astype(float)
        patient = e["pid"][held]
        np.testing.assert_array_equal(patient, z["p"])
        np.testing.assert_array_equal(y, z["y"])
        np.testing.assert_array_equal(valid, (xx[:, -1, 8] == 0) & np.isfinite(y[:, 3:]).any(1))
        np.testing.assert_array_equal(xx[:, -1, 1], z["dose"])
        patient = patient[valid]
        assert np.unique(patient).size == 1707
        y = y[valid, 3:]
        scores = {"map_sd": xx[valid, -12:, 0].std(1) * 15}

    def read(folder, stem, column):
        values = []
        for seed in SEEDS:
            with np.load(folder / f"{stem}{seed}.npz") as f:
                raw = f[column]
                if stem == "seed":
                    assert len(raw) == len(held)
                    values.append(raw[valid, ..., 3:])
                else:
                    assert len(raw) == len(part)
                    values.append(raw[held[valid], ..., 3:])
        out = np.stack(values).astype(float)
        assert np.isfinite(out).all()
        return out

    def weights(folder, stem, column):
        values = []
        for seed in SEEDS:
            with np.load(folder / f"{stem}{seed}.npz") as f:
                a = f[column]
                assert a.shape == (len(held) if stem == "seed" else len(part), 4)
                values.append(a[valid] if stem == "seed" else a[held[valid]])
        w = np.stack(values).astype(float)
        np.testing.assert_allclose(w.sum(-1), 1., atol=2e-5)
        assert np.isfinite(w).all() and w.min() >= 0
        return w[..., None]

    def sd(variance):
        return 15 * np.sqrt(variance).mean(-1)

    means = {}
    for name, folder, stem, key, weight, var in [
        ("adaptive", args.current, "pred", "mu", "adaptive", "var"),
        ("full", args.previous, "pred", "full_mu", "full_w", "full_var"),
        ("original", args.frozen, "seed", "path_fact", "original", None),
    ]:
        mu = read(folder, stem, key)
        w = weights(folder, stem, weight)
        assert mu.shape == (3, len(patient), 4, 5)
        m = means[name] = (w * mu).sum(2)
        between_path = (w * (mu - m[:, :, None, :]) ** 2).sum(2).mean(0)
        scores[name + "_path"] = sd(between_path)
        if var is not None:
            v = read(folder, stem, var)
            assert v.shape == m.shape and v.min() >= 0
            other = v.mean(0) + m.var(0)
            scores[name + "_total"] = sd(other + between_path)
            scores[name + "_no_path"] = sd(other)
    for name in ("gru", "ehr"):
        means[name] = read(args.frozen, "seed", name)
    for name, m in means.items():
        assert m.shape == (3, len(patient), 5)
        scores[name + "_seed"] = sd(m.var(0))
    assert all(np.isfinite(s).all() and s.shape == patient.shape for s in scores.values())
    # Future MAP masks only apply to errors, never to the uncertainty rankings.
    errors = np.column_stack([15 * np.nanmean(abs(means[k].mean(0) - y), axis=1) for k in MODELS])
    assert np.isfinite(errors).all()
    return patient, scores, errors


def retained(ordered, mass, target):
    x = mass[ordered]
    before = x.cumsum() - x
    keep = np.empty_like(mass)
    keep[ordered] = np.clip(target - before, 0, x)
    np.testing.assert_allclose(keep.sum(), target, atol=1e-8)
    return keep


def ranked_risk(ordered, group, mass, errors, draws, target):
    """Re-cut every replicate at the weighted quantile, including fractional ties."""
    n = draws.shape[1]
    x, g, e = mass[ordered], group[ordered], errors[ordered]
    cs = x.cumsum()
    radius = 2.3 * np.sqrt(n)
    # Patients can recur at many ranks. Collapse only the prefix retained by every draw.
    while True:
        left = np.searchsorted(cs, target - radius)
        right = min(len(g), np.searchsorted(cs, target + radius) + 1)
        prefix = draws @ np.bincount(g[:left], x[:left], minlength=n)
        limit = draws @ np.bincount(g[:right], x[:right], minlength=n)
        if prefix.max() <= target + 1e-9 and limit.min() >= target - 1e-9:
            break
        radius *= 2
        assert radius < 10*n
    sums = np.zeros((n, e.shape[1]))
    np.add.at(sums, g[:left], x[:left, None] * e[:left])
    num = draws @ sums
    band = slice(left, right)
    for start in range(0, len(draws), 96):
        b = slice(start, start + 96)
        weights = draws[b][:, g[band]] * x[band]
        kept = np.clip(target - prefix[b, None] - weights.cumsum(axis=1) + weights, 0, weights)
        np.testing.assert_allclose(kept.sum(1) + prefix[b], target, rtol=1e-9)
        num[b] += kept @ e[band]
    return num / target


def save(folder, name, rows):
    with (folder / f"{name}.csv").open("w", newline="", encoding="utf8") as f:
        w = csv.DictWriter(f, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)


def run(args):
    tic = time.monotonic()
    patient, scores, errors = load(args)
    _, g, sizes = np.unique(patient, return_inverse=True, return_counts=True)
    n = len(sizes)
    mass = 1.0 / sizes[g]
    population = (mass @ errors) / n
    np.testing.assert_allclose(population[1:], [8.0554636, 8.0618022, 8.0983955, 8.1638210], atol=1e-6)
    ticket = np.random.default_rng(27).random(len(g))
    counts = np.random.default_rng(411).multinomial(n, np.full(n, 1/n), args.reps).astype(float)
    summaries, comparisons = [], []
    for pct in (50, 80):
        target = pct * n / 100
        context = dict(coverage_pct=pct, groups=n, origins=len(g), boot_reps=args.reps)
        point, bootstrap, keep = {}, {}, {}
        for ranker, s in scores.items():
            order = np.lexsort((ticket, s))
            selected = keep[ranker] = retained(order, mass, target)
            point[ranker] = selected @ errors / target
            bootstrap[ranker] = ranked_risk(order, g, mass, errors, counts, target)
            low, high = np.quantile(bootstrap[ranker], [.025, .975], axis=0)
            mask = selected > 1e-9
            for j, model in enumerate(MODELS):
                summaries.append(dict(**context, model=model, ranker=ranker,
                                      kept_origins=int(mask.sum()), kept_groups=np.unique(g[mask]).size,
                                      mae=point[ranker][j], lo=low[j], hi=high[j],
                                      all_mae=population[j]))
        np.testing.assert_allclose(point["full_total"][1],
                                   {50: 6.72871952, 80: 7.36534419}[pct], atol=1e-6)

        def compare(kind, ranker, j, ref_ranker, k):
            low, high = np.quantile(bootstrap[ranker][:, j] - bootstrap[ref_ranker][:, k], [.025, .975])
            lhs, rhs = point[ranker][j], point[ref_ranker][k]
            comparisons.append(dict(**context, comparison=kind, model=MODELS[j], ranker=ranker,
                                    ref_model=MODELS[k], ref_ranker=ref_ranker,
                                    mae=lhs, ref_mae=rhs, delta=lhs-rhs, lo=low, hi=high,
                                    exchanged_mass=np.abs(keep[ranker]-keep[ref_ranker]).sum()/(2*n)))

        for ranker in scores:
            if ranker != PRIMARY:
                compare("ranking_only", PRIMARY, 0, ranker, 0)
            if ranker != "map_sd":
                j = MODELS.index(ranker.split("_")[0])
                compare("own_vs_map_sd", ranker, j, "map_sd", j)
                if j != 0:
                    compare("joint", PRIMARY, 0, ranker, j)
        for ranker in (PRIMARY, "map_sd", "full_total"):
            for j in range(1, len(MODELS)):
                compare("same_cases", ranker, 0, ranker, j)
        print(f"Coverage {pct}%: {point[PRIMARY][0]:.6f}, {len(scores)} rankings, "
              f"{time.monotonic() - tic:.1f} s", flush=True)
    args.output.mkdir(exist_ok=True, parents=True)
    save(args.output, "risk", summaries)
    save(args.output, "paired", comparisons)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--current", type=Path, default=HERE.parent / "private")
    ap.add_argument("--previous", type=Path, default=ROOT / "resiworld_evidence_20261218/private")
    ap.add_argument("--events", type=Path, default=ROOT / "resiworld_paths_20261218/clinical/private/events.npz")
    ap.add_argument("--frozen", type=Path)
    ap.add_argument("--output", type=Path, default=HERE)
    ap.add_argument("--reps", type=int, default=2000)
    opt = ap.parse_args()
    if opt.frozen is None:
        matches = list(ROOT.glob("resiworld_replay_clinical*/PRIVATE"))
        if len(matches) != 1:
            ap.error("Please specify --frozen for the clinical comparator archive.")
        opt.frozen = matches[0]
    run(opt)
