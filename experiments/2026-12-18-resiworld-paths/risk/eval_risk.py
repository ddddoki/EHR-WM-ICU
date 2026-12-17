"""Evaluate selective prediction of true simulated schedule contrasts.

Usage: python risk/eval_risk.py OLD_DIR NEW_DIR OUTPUT_DIR
Input files: pred1203.npz, pred1204.npz, pred1205.npz plus old priors.npz. See PROTOCOL.md.
No patient-level records or predictions are written by this script.
"""
from pathlib import Path
import os

for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "1"

import argparse
from contextlib import ExitStack
import csv
import itertools
import json
import time

import numpy as np


LEGACY = ("aligned", "replay")
NEW = ("base", "spec", "time", "static", "joint")
SEEDS = (1203, 1204, 1205)
COVERS = (50, 80, 100)
CELLS = list(itertools.product((0, 4), ("old", "recent"), (.2, .6), (.15, .35)))
C = len(CELLS)
LEFT, RIGHT = (0, 0, 1), (1, 2, 2)
PAIRS = ("hold-taper", "hold-stop", "taper-stop")
HORIZONS = np.arange(30, 241, 30)
R = C * len(PAIRS) * len(HORIZONS)
RNG_SEED = 20261218


def save_csv(out, stem, rows):
    with (out / (stem + ".csv")).open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def fetch(f, key, shape=None):
    x = np.asarray(f[key], dtype=np.float64)
    if (shape is not None and x.shape != shape) or not np.isfinite(x).all():
        raise ValueError(f"Malformed {key}: {x.shape}, expected {shape} with finite values")
    return x


def pair(q, add=False):
    """Replace each plan triple on the penultimate axis by its three pairwise contrasts/sums."""
    a = q[..., LEFT, :]
    b = q[..., RIGHT, :]
    return a + b if add else a - b


def strata(q):
    # [cell, patient, pair, horizon] -> [cell*pair*horizon, patient]
    return np.ascontiguousarray(q.transpose(0, 2, 3, 1)).reshape(R, -1)


def signals(files, split, model, shape, seed_data=None):
    """One score for each observation; seed uncertainty remains separate from path uncertainty."""
    raw = np.stack([fetch(f, split + "_" + model, shape) for f in files])
    mean = strata(pair(raw.mean(0)))
    scores = {"seed_delta": strata(pair(raw).var(0)),
              "magnitude": np.abs(mean)}
    scores["magnitude_reverse"] = -scores["magnitude"]
    if model == "gru":
        return mean, scores

    bsum = np.zeros_like(mean)
    bdelta = np.zeros_like(mean)
    total = strata(pair(raw.var(0), add=True))
    for seed, f, mu in zip(SEEDS, files, raw):
        prefix = split + "_" + model + "_"
        w = fetch(f, prefix + "w", shape[:2] + (4,))
        if np.min(w) < 0 or not np.allclose(w.sum(2), 1, atol=2e-5, rtol=0):
            raise ValueError(prefix + "w is not a normalized nonnegative path weight")
        w = (w / w.sum(2, keepdims=True))[..., None, None]
        p = fetch(f, prefix + "path", shape[:2] + (4, 3, 8))
        weighted = (w * p).sum(2)
        if not np.allclose(weighted, mu, atol=2e-5, rtol=2e-5):
            raise ValueError(f"{prefix} path means differ by {np.max(np.abs(weighted - mu))}")
        p = p - weighted[:, :, None]
        B = (w * p**2).sum(2)
        B_delta = (w * pair(p)**2).sum(2)
        del p
        var = fetch(f, prefix + "var", shape)
        if (var < 0).any() or (var + 2e-5*(1+var) < B).any():
            raise ValueError(f"{prefix} total variance must be nonnegative and at least B")
        level = strata(pair(B, add=True))
        delta = strata(B_delta)
        marginal = strata(pair(var, add=True))
        bsum += level / len(files)
        bdelta += delta / len(files)
        total += marginal / len(files)
        if seed_data is not None:
            truth, ties, outputs = seed_data
            d = strata(pair(mu))
            for rule, score in (("random", None), ("path_delta", delta), ("path_sum", level),
                                ("total", marginal), ("magnitude", np.abs(d))):
                rank = None if score is None else np.lexsort((ties, score), axis=1)
                for coverage in COVERS:
                    k = round(shape[1] * coverage / 100)
                    mae, mse, _ = select(np.abs(d-truth), rank, k)
                    outputs.append(dict(model=model, seed=seed, rule=rule, target_pct=coverage,
                                        coverage=k/shape[1], **summaries(mae,mse)))
    scores.update(path_delta=bdelta, path_sum=bsum, total=total)
    return mean, scores


def rank_features(ref, x):
    # First and second powers of centered validation midranks. Handle ties and flat features.
    z = np.empty_like(x)
    for i, a in enumerate(ref.T):
        if np.min(a) == np.max(a):
            z[:, i] = 0.
        else:
            sorted_ref = np.sort(a)
            b = x[:, i]
            z[:, i] = (np.searchsorted(sorted_ref, b, "left")
                       + np.searchsorted(sorted_ref, b, "right")) / (2 * len(a)) - .5
    return np.stack((z, z*z), axis=2).reshape(len(x), -1)


def add_fits(val, test, loss, folds):
    """Fit two nested error predictors with identical calibration folds, regularization and inputs."""
    keys = ("path_sum", "total", "seed_delta", "magnitude", "path_delta")
    fits = (("base_fit", 8), ("plus_fit", 10))
    for name, _ in fits:
        val[name] = np.zeros_like(loss)
        test[name] = np.zeros_like(test[keys[0]])
    for r in range(len(loss)):
        X = np.column_stack([val[k][r] for k in keys])
        Z = np.column_stack([test[k][r] for k in keys])
        for f in (0, 1):
            train, holdout = folds != f, folds == f
            ref = X[train]
            A = rank_features(ref, ref)
            Xo = rank_features(ref, X[holdout])
            Zo = rank_features(ref, Z)
            center = A.mean(0)
            A -= center
            Xo -= center
            Zo -= center
            y = loss[r, train]
            a = y.mean()
            gram = A.T @ A + len(y) * .001 * np.eye(A.shape[1])
            rhs = A.T @ (y-a)
            for name, d in fits:
                coef = np.linalg.solve(gram[:d, :d], rhs[:d])
                val[name][r, holdout] = a + Xo[:, :d] @ coef
                test[name][r] += .5 * (a + Zo[:, :d] @ coef)


def valid_threshold(cal, scores, coverage, coins):
    """Freeze per-stratum validation cutoffs. Randomize boundary ties with validation probability."""
    k = round(cal.shape[1] * coverage / 100)
    partial = np.partition(cal, (k-1, k), axis=1)
    left, right = partial[:, k-1:k], partial[:, k:k+1]
    mid = .5 * (left + right)
    occupied = (cal == mid).sum(1, keepdims=True)
    prob = np.divide(k - (cal < mid).sum(1, keepdims=True), occupied,
                     out=np.full_like(mid, .5), where=occupied > 0)
    return (scores < mid) | ((scores == mid) & (coins < prob))


def select(loss, rank, k):
    """Return stratum MAE / MSE and patient contributions, allowing for the test quantile."""
    n = loss.shape[1]
    if rank is None or k == n:
        # Expected absolute/squared loss under random selection at a fixed size.
        contributions = loss
        mse = (loss*loss).mean(1)
    else:
        # Influence of estimating the selection threshold is (-I/c+1) * E[L|score=q].
        ordered = np.take_along_axis(loss, rank, axis=1)
        half = max(1, min(k, n-k, round(n**.62)))
        local = ordered[:, k-half:k+half].mean(1, keepdims=True)
        kept = ordered[:, :k]
        mse = (kept*kept).mean(1)
        contributions = np.broadcast_to(local, loss.shape).copy()
        np.put_along_axis(contributions, rank[:, :k], local + (kept-local)*(n/k), axis=1)
    mae = contributions.mean(1)
    patient = contributions.reshape(C, 24, n).mean(1)
    return mae, mse, patient


def estimate(v):
    """Conditional on training and calibration. Independent cells; paired patients within cell."""
    point = v.mean()
    half = 1.96 * np.sqrt(v.var(axis=1, ddof=1).sum() / v.shape[1]) / v.shape[0]
    return float(point), float(point - half), float(point + half)


def summaries(mae, mse):
    return {"mae": float(mae.mean()), "rmse": float(np.sqrt(mse.mean()))}


def breakdown(rows, tag, mae, mse):
    for by, categories in GROUPS.items():
        for desc, ix in categories.items():
            rows.append(dict(**tag, by=by, category=desc, **summaries(mae[ix], mse[ix])))


def group_masks():
    weights = list(itertools.product(CELLS, PAIRS, HORIZONS))
    a = {}
    for i, key in enumerate(("feedback", "pulse", "sd", "gain_cv")):
        a[key] = {v: np.array([c[i] == v for c, _, _ in weights])
                  for v in sorted(set(c[i] for c in CELLS))}
    a["cell"] = {"/".join(map(str,v)): np.array([c == v for c, _, _ in weights]) for v in CELLS}
    a["pair"] = {v: np.array([p == v for _, p, _ in weights]) for v in PAIRS}
    a["minutes"] = {v: np.array([h == v for _, _, h in weights]) for v in HORIZONS}
    return a


GROUPS = group_masks()


def hide_conditions(a):
    # Keep timing, noise level, plan pair and horizon, pool feedback and gain variability.
    return a.reshape(2,2,2,2,24,-1).transpose(1,2,4,0,3,5).reshape(R//4,-1)


def blind_check(model, cal, scores, loss_v, loss, folds, ties):
    """Alternate calibration without access to the feedback/CV cell, using observed variables only."""
    keys = ("magnitude", "seed_delta", "path_delta", "path_sum", "total")
    val = {key:hide_conditions(cal[key]) for key in keys if key in cal}
    test = {key:hide_conditions(scores[key]) for key in keys if key in scores}
    if model != "gru":
        add_fits(val, test, hide_conditions(loss_v), np.tile(folds, 4))
    z = hide_conditions(loss)
    coins = hide_conditions(ties)
    rows = []
    for rule in ("random", *test.keys()):
        rank = None if rule == "random" else np.lexsort((coins, test[rule]), axis=1)
        ordered = z if rank is None else np.take_along_axis(z, rank, axis=1)
        for coverage in COVERS:
            k = round(z.shape[1] * coverage / 100)
            if rank is None or coverage == 100:
                retained = ordered
                transfer = z
                actual = k/z.shape[1]
            else:
                retained = ordered[:, :k]
                mask = valid_threshold(val[rule], test[rule], coverage, coins)
                transfer = z[mask]
                actual = float(mask.mean())
            rows.append(dict(model=model,rule=rule,target_pct=coverage,
                             coverage=k/z.shape[1],mae=float(retained.mean()),
                             transfer_coverage=actual,
                             transfer_mae=float(transfer.mean()) if transfer.size else None))
    return rows

def get_truth(files, split):
    key = split + "_truth"
    y = fetch(files[0], key)
    if y.ndim != 4 or y.shape[0] != C or y.shape[2:] != (3, 8) or y.shape[1] < 8:
        raise ValueError(f"Unexpected truth shape {y.shape}")
    for f in files[1:]:
        if not np.allclose(fetch(f, key, y.shape), y, atol=1e-6, rtol=1e-6):
            raise ValueError("Truth differs across seeds")
    return strata(pair(y)), y.shape


def alt_scores(files, model, shape, archive):
    """Fix model point forecasts. Recompute only the across-path contrast variance."""
    result = {k: np.zeros((R, shape[1])) for k in ("path_prior", "path_equal", "path_shifted")}
    base_shape = shape[:2] + (4,)
    prefix = "test_" + model + "_"
    for seed, f in zip(SEEDS, files):
        alpha = fetch(f, prefix + "w", base_shape)
        if model in LEGACY:
            prior = fetch(archive, f"{model}{seed}", base_shape)
        else:
            prior = fetch(f, prefix + "prior_w", base_shape)
        if np.min(prior) < 0 or not np.allclose(prior.sum(2), 1, atol=2e-5, rtol=0):
            raise ValueError(prefix + "prior_w not a probability vector")
        path = fetch(f, prefix + "path", shape[:2] + (4, 3, 8))
        # For old replay, the archived *_prior array used a different window.
        if model != "replay":
            np.testing.assert_allclose((prior[..., None, None]*path).sum(2),
                                       fetch(f, prefix + "prior", shape), atol=8e-6, rtol=5e-5)
        contrast = pair(path)
        for key, weights in (("path_prior", prior), ("path_equal", np.full_like(prior, .25)),
                             ("path_shifted", np.roll(alpha, 1, axis=1))):
            w = (weights / weights.sum(2, keepdims=True))[..., None, None]
            centered = contrast - (w * contrast).sum(2, keepdims=True)
            result[key] += strata((w * centered**2).sum(2)) / len(files)
    return result


def by_magnitude(model, scores, loss, truth, ties):
    """Descriptive check at the same predicted contrast scale; no outcome in stratification."""
    order = np.lexsort((ties, scores["magnitude"]), axis=1)
    rows = []
    for q, ids in enumerate(np.array_split(order, 4, axis=1), 1):
        obs = np.take_along_axis(loss, ids, axis=1)
        magnitude = np.take_along_axis(np.abs(truth), ids, axis=1)
        coins = np.take_along_axis(ties, ids, axis=1)
        n = ids.shape[1]
        for rule in ("random", "seed_delta", "path_delta", "path_prior", "path_equal", "total"):
            if rule != "random":
                if rule not in scores:
                    continue
                v = np.take_along_axis(scores[rule], ids, axis=1)
                rank = np.lexsort((coins, v), axis=1)
                costs = np.take_along_axis(obs, rank, axis=1)
                signal = np.take_along_axis(magnitude, rank, axis=1)
            else:
                costs, signal = obs, magnitude
            for coverage in (50, 80):
                k = round(n * coverage / 100)
                m = n if rule == "random" else k
                sel = costs[:, :m]
                rows.append(dict(model=model, quartile=q, rule=rule, target_pct=coverage, coverage=k/n,
                                 mae=float(sel.mean()), change_vs_random=float(sel.mean()-obs.mean()),
                                 mean_abs_truth=float(signal[:, :m].mean())))
    return rows


def evaluate(old, new, archive, out):
    vtruth, vshape = get_truth(old + new, "val")
    truth, shape = get_truth(old + new, "test")
    nv, n = vshape[1], shape[1]
    rng = np.random.default_rng(RNG_SEED)
    folds = rng.permutation(nv) % 2
    ties = rng.random((R, n))
    rows, transferred, details, comparisons = [], [], [], []
    seeds, blind, grouped, quartiles = [], [], [], []
    contributions = {}
    shared_scores = {}
    models = LEGACY + (NEW if new else ())
    for model in ("gru", *models):
        files = new if model in NEW else old
        pv, cal = signals(files, "val", model, vshape)
        pred, scores = signals(files, "test", model, shape, (truth,ties,seeds))
        if model == "gru":
            gv, gt = cal["seed_delta"], scores["seed_delta"]
        else:
            add_fits(cal, scores, np.abs(pv-vtruth), folds)
            cal["gru_score"], scores["gru_score"] = gv, gt
            scores.update(alt_scores(files, model, shape, archive))
            if model == "joint":
                scores.update(shared_scores)
            else:
                shared_scores["score_" + model] = scores["path_delta"]
        loss = np.abs(pred-truth)
        quartiles.extend(by_magnitude(model, scores, loss, truth, ties))
        blind.extend(blind_check(model, cal, scores, np.abs(pv-vtruth), loss, folds, ties))
        for rule in ("random", *scores.keys()):
            if rule == "random":
                rank = None
                ordered_truth = np.abs(truth)
            else:
                rank = np.lexsort((ties, scores[rule]), axis=1)
                ordered_truth = np.take_along_axis(np.abs(truth), rank, axis=1)
            for coverage in COVERS:
                tag = dict(model=model, rule=rule, target_pct=coverage)
                k = round(n * coverage / 100)
                mae, mse, patient = select(loss, rank, k)
                point, lo, hi = estimate(patient)
                assert np.isclose(mae.mean(), point)
                contributions[model, rule, coverage] = patient
                kept_truth = ordered_truth if rank is None else ordered_truth[:, :k]
                energy = np.mean(kept_truth**2)
                rows.append(dict(**tag, coverage=k/n, **summaries(mae,mse), lo=lo, hi=hi,
                                 mean_abs_truth=kept_truth.mean(),
                                 relative_rmse=np.sqrt(mse.mean()/energy) if energy > 0 else None))
                breakdown(details, tag, mae, mse)
                if rule != "random" and rule not in cal:
                    continue
                if rank is None or coverage == 100:
                    transferred.append(dict(**tag, coverage=k/n, min_coverage=k/n, max_coverage=k/n,
                                            **summaries(mae,mse)))
                else:
                    mask = valid_threshold(cal[rule], scores[rule], coverage, ties)
                    cov = mask.mean(1)
                    selected = loss[mask]
                    if len(selected):
                        tr_mae, tr_rmse = float(selected.mean()), float(np.sqrt(np.mean(selected**2)))
                    else:
                        tr_mae, tr_rmse = None, None
                    transferred.append(dict(**tag, coverage=mask.mean(), min_coverage=cov.min(),
                                            max_coverage=cov.max(), mae=tr_mae, rmse=tr_rmse))
        print(f"Finished {model}", flush=True)
        del pv, cal, pred, scores

    def compare(m1, r1, m2, r2, cov):
        left, right = contributions[m1,r1,cov], contributions[m2,r2,cov]
        tag = dict(model=m1, rule=r1, other_model=m2, other_rule=r2, target_pct=cov)
        delta, lo, hi = estimate(left-right)
        comparisons.append(dict(**tag, mae_difference=delta, lo=lo, hi=hi))
        for feedback in (0, 4):
            mask = np.array([c[0] == feedback for c in CELLS])
            diff, lo, hi = estimate((left-right)[mask])
            grouped.append(dict(**tag, feedback=feedback, mae=left[mask].mean(), other_mae=right[mask].mean(),
                                mae_difference=diff, lo=lo, hi=hi))

    for pct in COVERS:
        for model in models:
            for m, rule, cov in contributions:
                if m == model and cov == pct and rule != "path_delta":
                    compare(model, "path_delta", model, rule, pct)
            compare(model, "plus_fit", model, "base_fit", pct)
            for rule in ("random", "seed_delta", "magnitude", "magnitude_reverse"):
                compare(model, "path_delta", "gru", rule, pct)
        for rule in ("path_delta", "seed_delta", "random", "base_fit", "plus_fit"):
            compare("aligned", rule, "replay", rule, pct)
            if new:
                for other in models[:-1]:
                    compare("joint", rule, other, rule, pct)
        compare("gru", "seed_delta", "gru", "random", pct)

    out.mkdir(parents=True, exist_ok=True)
    save_csv(out, "risk", rows)
    save_csv(out, "by_magnitude", quartiles)
    save_csv(out, "paired", comparisons)
    save_csv(out, "paired_feedback", grouped)
    save_csv(out, "transfer", transferred)
    save_csv(out, "breakdown", details)
    save_csv(out, "seed_risk", seeds)
    save_csv(out, "blind", blind)
    meta = dict(seeds=SEEDS, tie_seed=RNG_SEED, calibration_per_cell=nv, test_per_cell=n,
                test_patients=n*C, n_strata=R, cells=CELLS, pairs=PAIRS, horizons=HORIZONS.tolist(),
                n_kept_per_stratum={str(p):round(n*p/100) for p in COVERS},
                interval="95% pointwise, patient-level stratified influence function, conditional on fit and calibration")
    (out / "risk_metadata.json").write_text(json.dumps(meta,indent=2)+"\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("old", type=Path)
    parser.add_argument("new", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--old-only", action="store_true", help="reproduce old selectors without new data")
    args = parser.parse_args()
    start = time.monotonic()
    with ExitStack() as stack:
        def load(inp):
            return [stack.enter_context(np.load(inp / f"pred{s}.npz", allow_pickle=False)) for s in SEEDS]
        archive = stack.enter_context(np.load(args.old / "priors.npz", allow_pickle=False))
        evaluate(load(args.old), [] if args.old_only else load(args.new), archive, args.output)
    print(f"Elapsed {time.monotonic()-start:.2f} s", flush=True)


if __name__ == "__main__":
    main()
