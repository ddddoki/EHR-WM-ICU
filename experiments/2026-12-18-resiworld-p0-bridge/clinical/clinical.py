"""Frozen clinical full head, plans and patient-paired assessments. Write aggregates only."""
from pathlib import Path
import argparse
import csv
import json
import os
import sys

os.umask(0o077)
sys.dont_write_bytecode = True
for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[name] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
SEEDS = (1203, 1204, 1205)
BOOT_SEED = 20261218
B = 5000
TIME = np.arange(1, 9) / 2
EARLY, LATE = TIME <= 1, TIME >= 2


def save(path, rows):
    if not rows:
        return
    with path.open("w", newline="", encoding="utf8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def load_train(folder):
    # Reuse the actual full implementation. train.py selects CPU at import.
    sys.path.insert(0, str(folder))
    if "--cpu" not in sys.argv:
        sys.argv.append("--cpu")
    import train
    assert Path(train.__file__).resolve() == (folder / "train.py").resolve()
    torch.set_num_threads(2)
    return train


def schedules(x, recorded, new):
    hold = np.repeat(x[:, -1:, 1:3], 8, axis=1)
    plans = dict(hold=hold, taper=hold.copy(), stop=hold.copy())
    plans["taper"][:, :, 0] *= np.array([2, 2, 1, 1, 0, 0, 0, 0], "f") / 3
    plans["stop"][:, :, 0] = 0.
    if new is not None:
        plans["new"] = hold.copy()
        plans["new"][:, :, 0] = new[:, None]
    # The following two are retrospective references only.
    plans["recorded_ne"] = hold.copy()
    plans["recorded_ne"][:, :, 0] = recorded[:, :, 0]
    plans["recorded"] = recorded
    return plans


def head(train, folder, seed, kind):
    ck = torch.load(folder / f"head{seed}_{kind}.pt", map_location="cpu", weights_only=True)
    model = train.Head(len(ck["loc"])).eval()
    model.load_state_dict(ck["params"])
    assert sum(v.numel() for v in model.parameters()) == 5869
    return model, ck["loc"], ck["scale"]


@torch.inference_mode()
def forecast(train, folder, seed, x, p, plans, ll, gain, fixed=True):
    """Use one state, prior, and historical score across every schedule at an origin."""
    models = {kind: head(train, folder, seed, kind)
              for kind in (["full", "fixed"] if fixed else ["full"])}
    predictions = {}
    contrasts, weights, means = [], [], []
    for sl in train.slices(len(x), 1024):
        xx, pp = train.T(x[sl]), train.T(p[sl])
        u = xx[:, -1, 1:2].clamp(0, 15)
        shared = {}
        for plan, a in plans.items():
            d = train.make(xx, train.T(a[sl]), pp)
            d["g0"] = torch.full_like(u, gain / 15)
            d["hold0"] = d["contrast"][:, 0] * pp[:, 1, 6:7] * u / u.log1p().clamp_min(1.e-5)
            d["full"] = train.T(ll[sl])
            features = d["f"]
            for kind, (model, loc, scale) in models.items():
                if kind == "fixed" and plan in ("taper", "stop", "recorded_ne"):
                    continue
                d["f"] = ((features - loc) / scale).clamp(-5, 5)
                mu, w, logits, contrast, _ = model(d, kind)
                if kind not in shared:
                    shared[kind] = w, logits
                assert torch.equal(w, shared[kind][0]) and torch.equal(logits, shared[kind][1])
                def add(key, prob):
                    v = (mu.double() * prob.double()[:, :, None]).sum(1)
                    predictions.setdefault(key, []).append(v.numpy())
                add(kind + "_" + plan, w)
                if kind == "full":
                    add("prior_" + plan, logits.softmax(1))
                    if plan == "recorded":
                        contrasts.append(contrast.numpy())
                        weights.append(w.numpy())
                        means.append(mu.numpy())
    out = {k: np.concatenate(v) for k, v in predictions.items()}
    assert all(np.isfinite(a).all() for a in out.values())
    b, w, mu = [np.concatenate(v) for v in [contrasts, weights, means]]
    expected = (b.astype("d") * w[:, :, None]).sum(1)
    assert np.max(abs(out["full_hold"] - out["full_stop"] - expected)) < 2.e-5
    return out, dict(full_b=b, full_w=w, full_mu=mu)


def patient_means(p, mat):
    _, i, count = np.unique(p, return_inverse=True, return_counts=True)
    v = np.asarray(mat, dtype=float).reshape(len(p), -1)
    assert np.isfinite(v).all()
    return np.column_stack([np.bincount(i, weights=x) / count for x in v.T])


def bootstrap(mat, median=None):
    """Use identical patient draws for every column, including paired differences."""
    n = len(mat)
    assert n >= 2
    rng = np.random.default_rng(BOOT_SEED)
    vals, med = [], []
    for j in range(0, B, 200):
        idx = rng.integers(n, size=(min(200, B-j), n))
        counts = np.bincount((idx + np.arange(len(idx))[:, None] * n).ravel(),
                             minlength=idx.size).reshape(idx.shape)
        vals.append(counts @ mat / n)
        if median is not None:
            med.append(np.median(median[idx], axis=1))
    ci = np.quantile(np.vstack(vals), [.025, .975], axis=0)
    q = np.quantile(np.concatenate(med), [.025, .975]) if med else None
    return ci, q


def plan_results(dst, p, x, obs, forecasts):
    # No outcome mask in the primary Figure 1 population.
    eligible = (x[:, -1, 8] == 0) & (x[:, -1, 1] > 1.e-5)
    summaries = []
    for label, mask, expected in [
            ("pre_ne", eligible, (1623, 15793)),
            ("pre_ne_late_map", eligible & obs[:, LATE].any(1), (1616, 15615))]:
        ids = p[mask]
        assert (np.unique(ids).size, len(ids)) == expected
        h, t, s = (forecasts["full_" + plan][:, mask] for plan in ("hold", "taper", "stop"))
        hold, taper, stop = [a.mean(0) for a in (h, t, s)]
        gaps = np.stack([abs(hold-stop), abs(hold-taper), abs(taper-stop)])
        signs = np.sign(h-s)
        vals = dict(mean_abs_hold_stop_mmhg=gaps[0], mean_abs_hold_taper_mmhg=gaps[1],
                    mean_abs_taper_stop_mmhg=gaps[2], mean_range_mmhg=gaps.max(0),
                    mean_closest_pair_mmhg=gaps.min(0), mean_hold_minus_stop_mmhg=hold-stop,
                    frac_hold_gt_stop=hold > stop, fraction_all_seeds_same_sign=(signs == signs[:1]).all(0),
                    fraction_ordered=(hold >= taper) & (taper >= stop),
                    mean_hold_mmhg=hold, mean_taper_mmhg=taper, mean_stop_mmhg=stop)
        means = patient_means(ids, np.column_stack(list(vals.values())))
        peak = patient_means(ids, gaps.max(0).max(1))[:, 0]
        peak_late = patient_means(ids, gaps.max(0)[:, LATE].max(1))[:, 0]
        ci, peak_ci = bootstrap(means, peak)
        table = means.mean(0).reshape(-1, 8)
        lo, hi = ci.reshape(2, -1, 8)
        rows = []
        for j, hour in enumerate(TIME):
            r = dict(hour=hour, **dict(zip(vals, table[:, j])), patients=len(peak), origins=len(ids))
            for k, key in enumerate(vals):
                r[key + "_lo"] = lo[k, j]
                r[key + "_hi"] = hi[k, j]
            rows.append(r)
        if label == "pre_ne_late_map":
            assert abs(rows[-1]["mean_abs_hold_stop_mmhg"] - .6913339912772952) < 2.e-5
        save(dst / ("horizons.csv" if label == "pre_ne" else "horizons_late_map.csv"), rows)
        summaries.append(dict(group=label, patients=len(peak), origins=len(ids),
                              median_patient_mean_peak_mmhg=np.median(peak),
                              peak_lo=peak_ci[0], peak_hi=peak_ci[1],
                              median_patient_mean_peak_late_only_mmhg=np.median(peak_late),
                              sign_agreement_4h=rows[-1]["fraction_all_seeds_same_sign"],
                              ordered_4h=rows[-1]["fraction_ordered"],
                              mean_abs_hold_stop_4h_mmhg=rows[-1]["mean_abs_hold_stop_mmhg"]))
        print("Plan diagnostic", summaries[-1], flush=True)
    save(dst / "plans.csv", summaries)


def load_events(previous, full):
    with np.load(previous / "events.npz") as f:
        part = f["part"]
        assert np.bincount(part).tolist() == [43433, 782, 23060]
        ix = part == 2
        x, recorded, y, p = [f[key][ix] for key in ("x", "a", "y", "pid")]
    with np.load(full / "evidence.npz") as f:
        ll = f["full"][ix]
    assert np.isfinite(x).all() and np.isfinite(recorded).all() and np.isfinite(ll).all()
    obs = np.isfinite(y) & (x[:, -1:, 8] == 0)
    late_rows = obs[:, LATE].any(1)
    assert (len(np.unique(p[late_rows])), late_rows.sum(), obs[:, LATE].sum()) == (1707, 22789, 66671)
    return ix, x, recorded, y.astype(float) * 15 + 75, p, ll, obs


def load_origin(file, p, x, recorded, y):
    with np.load(file) as f:
        assert np.array_equal(p, f["p"])
        assert np.allclose(y, f["y"], atol=1.e-4, equal_nan=True)
        raw = f["raw"]
        assert np.allclose(raw[:, [1, 9, 10, 11, 12, 17, 18, 19, 33]], x[:, -1], atol=1.e-5)
        assert (f["t"] < 3).all()
        info = f["info"]
        assert info.shape == (len(p), 14) and np.isfinite(info).all()
        assert np.array_equal(info[:, 6:] < 999, np.isfinite(y))
        assert (abs(recorded[:, 0, 0] - info[:, 1]) > 1.e-5).sum() == 6789
        assert (abs(x[:, -1, 1] - info[:, 0]) >= 1.e-5).sum() == 5431
        old = {name: f[k].astype(float) * 15 + 75 for name, k in [
            ("original_hold", "holdmu"), ("original_new", "indexmu"), ("original_recorded", "realmu")]
               if k in f}
    return info, raw, old


def infer(folder, previous, ix, x, ll, schedules, checks):
    train = load_train(folder)
    gain = json.loads((folder / "evidence_summary.json").read_text())["log_dose_gain"]
    assert abs(gain - 5.207179463451599) < 1.e-8
    full = folder / "private"
    fixed = all((full / f"head{s}_fixed.pt").is_file() for s in SEEDS)
    values = []
    for seed in SEEDS:
        with np.load(previous / f"cache{seed}.npz") as f:
            states = f["p"][ix]
        result, recon = forecast(train, full, seed, x, states, schedules, ll, gain, fixed)
        with np.load(full / f"pred{seed}.npz") as ref:
            errors = {k: float(np.max(abs(v - ref[k][ix]))) for k, v in recon.items()}
            assert max(errors.values()) < 2.e-5, errors
            for key, arm, w in [("full", "full", "full_w"), ("prior", "full", "full_prior"),
                                ("fixed", "fixed", "fixed_w")]:
                if key == "fixed" and not fixed:
                    continue
                recorded = (ref[arm + "_mu"][ix].astype(float) * ref[w][ix, :, None]).sum(1)
                assert np.max(abs(recorded - result[key + "_recorded"])) < 2.e-5
                # Use the exact archived values for the retrospective comparator.
                result[key + "_recorded"] = recorded
        checks[f"max_abs_reconstruction_error_seed{seed}"] = errors
        values.append(result)
        print("Reconstructed", seed, errors, flush=True)
    return {k: np.stack([v[k] for v in values]) * 15 + 75 for k in values[0]}


def origin_panels(root, p, y, obs, info, raw):
    next_action = np.minimum(info[:, 3], info[:, 4])
    before = obs & (info[:, 6:] < next_action[:, None] - 1.e-6)
    aligned = ((raw[:, 33] == 0) & (abs(info[:, 0] - raw[:, 9]) < 1.e-5)
               & (raw[:, 17] > 0) & (raw[:, 18] < 2/24))
    strict = before & aligned[:, None]
    with np.load(root / "resiworld_gain_20261217/meta_reserved.npz") as f:
        assert np.array_equal(f["p"], p)
        assert np.allclose(f["y"], y, equal_nan=True, atol=1.e-4)
        assert np.array_equal(f["obs"], obs)
        assert np.array_equal(f["align"], aligned)
        assert np.array_equal(f["stable"], strict)
        pairs = f["pairs"]
        i, j, h, _ = pairs[pairs[:, 3] == 1].T
        assert len(i) == 440 and np.unique(p[i]).size == 260
        assert np.array_equal(p[i], p[j]) and len(np.unique(np.r_[i, j])) == 880
        assert (abs(f["tm"][i] - f["tm"][j]) > 4.25).all()
        assert (strict[i, h] & strict[j, h] & (h < 2)).all()
        first = strict[:, :2].argmax(1)
        assert np.array_equal(h, first[i]) and np.array_equal(h, first[j])
    panels = {
        "late": obs & LATE, "early": obs & EARLY,
        "verified_early_before_next": strict & EARLY,
        "verified_late_before_next": strict & LATE,
        "early_before_next": before & EARLY, "late_before_next": before & LATE,
        "early_after_or_at_next": obs & ~before & EARLY,
        "late_after_or_at_next": obs & ~before & LATE,
        "30min": obs & (TIME == .5), "60min": obs & (TIME == 1),
        "4h": obs & (TIME == 4),
    }
    d = np.log1p(info[:, 1].clip(0, 15) / .2) - np.log1p(raw[:, 9].clip(0, 15) / .2)
    use = strict[:, :2].any(1) & (raw[:, 13] > 0) & (abs(d) > .03)
    assert use.sum() == 6484 and np.unique(p[use]).size == 1410
    assert use[i].all() and use[j].all() and (d[i]-d[j] >= .25-1.e-6).all()
    panels["first_eligible_delay_panel"] = use[:, None] & (first[:, None] == np.arange(8))
    return panels, (i, j, h), aligned, before


def coverage(p, obs, info, raw, aligned, before):
    known = raw[:, 33] == 0
    ne, other = info[:, 3], info[:, 4]
    rows = []
    for label, origins in [("all", np.ones(len(p), bool)), ("known_old", known),
                           ("verified_recent", aligned)]:
        for win, mask in [("early", EARLY), ("late", LATE)] + [
                (f"{int(60*h)}min", TIME == h) for h in TIME]:
            n = int(origins.sum())
            m = int(mask.sum()) * n
            present = obs[origins][:, mask]
            pre = before[origins][:, mask]
            cut = TIME[mask].max()
            ne_ch = ne[origins] <= cut + 1.e-6
            co_ch = other[origins] <= cut + 1.e-6
            valid = int(present.sum())
            post = valid - int(pre.sum())
            assayed = present.any(1)
            rows.append(dict(group=label, window=win, patients=len(np.unique(p[origins])),
                             origins=n, patients_observed=len(np.unique(p[origins][assayed])),
                             origins_observed=int(assayed.sum()), missing_origin_fraction=1-assayed.mean(),
                             slots=m, observed=valid, missing_slot_fraction=1-valid/m,
                             next_ne_by_end=int(ne_ch.sum()), next_ne_fraction=ne_ch.mean(),
                             next_other_by_end=int(co_ch.sum()), next_any_by_end=int((ne_ch | co_ch).sum()),
                             next_any_fraction=(ne_ch | co_ch).mean(),
                             origins_before_next=int(pre.any(1).sum()), observed_before_next=int(pre.sum()),
                             observed_at_or_after_next=post, fraction_observed_at_or_after_next=post/valid))
    return rows


def add_references(pred, old, root):
    pred.update({k: v[None] for k, v in old.items()})
    for tag, src in [("new", "resiworld_compensation_20261217/panel.npz"),
                     ("hold", "resiworld_gain_20261217/hold.npz")]:
        with np.load(root / src) as refs:
            for model in ("GRU", "EHR"):
                z = np.stack([refs[f"{model}_{s}"] for s in SEEDS]).astype(float)
                assert np.allclose(z.mean(0), refs[model], atol=1.e-6)
                assert np.isfinite(z).all()
                pred[model + "_" + tag] = z * 15 + 75


def score(dst, p, y, pred, panels, pair):
    """Patient-weighted MAE and within-patient differences. Ensemble before loss."""
    pred = {k: v for k, v in pred.items() if not k.endswith(("_stop", "_taper"))}
    assert all(v.shape[1:] == y.shape and np.isfinite(v).all() for v in pred.values())
    # Comparisons always report lhs minus rhs. Switching to the held new dose
    # is tested against both old-dose and recorded-course inputs.
    comparisons = [
        ("full_new", "full_hold"), ("full_new", "full_recorded"),
        ("full_hold", "full_recorded"), ("full_new", "full_recorded_ne"),
        ("full_recorded_ne", "full_recorded"),
    ]
    for plan in ("new", "hold", "recorded"):
        comparisons += [("full_" + plan, k + "_" + plan)
                        for k in ("prior", "fixed", "original", "GRU", "EHR")]
    comparisons += [(f"{k}_new", f"{k}_hold") for k in ("GRU", "EHR", "original", "prior", "fixed")]
    comparisons = [(a, b) for a, b in comparisons if a in pred and b in pred]
    metrics, paired, shifts = [], [], []
    for name, mask in [*panels.items(), ("within_patient", None)]:
        if mask is None:
            i, j, h = pair
            ids, points = p[i], 2 * len(i)
            def select(v):
                # Baseline subtraction cancels between predicted and observed response contrasts.
                return (v[..., i, h] - v[..., j, h])[..., None]
            def avg(v):
                return v[..., 0]
        else:
            active = mask.any(1)
            ids, points = p[active], int(mask.sum())
            used = mask[active]
            def select(v):
                return v[..., active, :]
            def avg(v):
                return np.where(used, v, 0.).sum(-1) / used.sum(-1)
        n = len(np.unique(ids))
        meta = dict(panel=name, patients=n, origins_or_pairs=len(ids), observed_slots=points)
        target = select(y)
        losses, ensemble = {}, {}
        for k, v in pred.items():
            z = select(v)
            ensemble[k] = z.mean(0)
            err = avg(abs(ensemble[k] - target))
            seed_errors = avg(abs(z - target)) if len(z) == 3 else np.empty((0, len(ids)))
            losses[k] = patient_means(ids, np.vstack([err, seed_errors]).T)
        gap_keys = [("full_new", "full_hold"), ("full_new", "full_recorded"),
                    ("full_new", "prior_new"), ("full_hold", "full_recorded"),
                    ("full_recorded", "prior_recorded")]
        gap_keys = [(a, b) for a, b in gap_keys if a in pred and b in pred]
        gaps = [patient_means(ids, avg(abs(ensemble[a]-ensemble[b]))) for a, b in gap_keys]
        values = list(losses.values())
        for a, b in comparisons:
            width = min(losses[a].shape[1], losses[b].shape[1])
            values.append(losses[a][:, :width] - losses[b][:, :width])
        values += gaps
        means = np.column_stack([v[:, 0] for v in values])
        ci, _ = bootstrap(means)
        def row(j):
            estimates = values[j].mean(0)
            return dict(estimate=estimates[0], lo=ci[0, j], hi=ci[1, j],
                        **{f"seed{s}": estimates[i+1] if len(estimates) > 1 else ""
                           for i, s in enumerate(SEEDS)})
        for j, k in enumerate(pred):
            metrics.append(dict(**meta, model=k, **row(j)))
        for j, (a, b) in enumerate(comparisons, len(pred)):
            paired.append(dict(**meta, model=a, ref=b, **row(j)))
        for j, (a, b) in enumerate(gap_keys, len(pred)+len(comparisons)):
            shifts.append(dict(**meta, model=a, ref=b, **row(j)))
        print(name, n, len(ids), points, {k: round(v[:, 0].mean(), 6) for k, v in losses.items()
              if k in ("full_new", "full_hold", "full_recorded", "GRU_new", "EHR_new")}, flush=True)
    expected = {
        "late": (1707, 22789, dict(full_recorded=8.0554636052, prior_recorded=8.053506721,
                                  fixed_recorded=8.0530390492, original_new=8.0793838525,
                                  GRU_new=8.116442305, EHR_new=8.233418918)),
        "verified_early_before_next": (1420, 6679, dict(original_new=7.053657957,
                                                        GRU_new=7.097458747, EHR_new=7.162570919)),
        "within_patient": (260, 440, dict(original_new=8.87130126, GRU_new=8.809634478,
                                          EHR_new=8.96583927)),
    }
    for panel, (patients, samples, archive) in expected.items():
        if panel not in panels and panel != "within_patient":
            continue
        for r in metrics:
            if r["panel"] != panel:
                continue
            assert (r["patients"], r["origins_or_pairs"]) == (patients, samples)
            if r["model"] in archive:
                assert abs(r["estimate"] - archive[r["model"]]) < 2.e-5, r
    save(dst / "mae.csv", metrics)
    save(dst / "paired.csv", paired)
    save(dst / "absolute_shift.csv", shifts)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--base", type=Path, default=HERE.parents[1], help="root containing prior study folders")
    ap.add_argument("--output", type=Path, default=HERE / "results")
    ap.add_argument("--cpu", action="store_true", help="CPU is always used")
    args = ap.parse_args()
    root, dst = args.base.resolve(), args.output.resolve()
    dst.mkdir(exist_ok=True, parents=True)
    folder = root / "resiworld_evidence_20261218"
    previous = root / "resiworld_paths_20261218/clinical/private"
    ix, x, recorded, y, p, ll, obs = load_events(previous, folder / "private")
    origin = root / "resiworld_p0_feedback_20261216/pred_reserved.npz"
    info, raw, old = load_origin(origin, p, x, recorded, y)
    panels, pair, aligned, before = origin_panels(root, p, y, obs, info, raw)
    checks = dict(seeds=SEEDS, bootstrap=B, bootstrap_seed=BOOT_SEED,
                  numpy=np.__version__, torch=str(torch.__version__),
                  patients=int(len(np.unique(p))), origins=len(p),
                  old_mismatch=int((abs(raw[:, 9]-info[:, 0]) >= 1.e-5).sum()),
                  first_bin_mismatch=int((abs(recorded[:, 0, 0]-info[:, 1]) > 1.e-5).sum()))
    save(dst / "coverage.csv", coverage(p, obs, info, raw, aligned, before))
    plans = schedules(x, recorded, info[:, 1])
    print("Alignment verified", checks, flush=True)
    pred = infer(folder, previous, ix, x, ll, plans, checks)
    plan_results(dst, p, x, obs, pred)
    add_references(pred, old, root)
    score(dst, p, y, pred, panels, pair)
    checks["verified"] = "archived masks, matched pairs, full predictions, plan contrast, reference MAE"
    (dst / "checks.json").write_text(json.dumps(checks, indent=2) + "\n", encoding="utf8")
    print("Clinical evaluation complete", flush=True)


if __name__ == "__main__":
    main()
