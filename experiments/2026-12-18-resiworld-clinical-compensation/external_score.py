"""Score fixed MIMIC models against paired, uncalibrated eICU forecasts.

All private archives are read locally with allow_pickle=False. No eICU parameter
is fitted. Only counts, losses and aggregate numerical checks are exported.
The two archived folders are expected under --root. New forecasts are in
standardized MAP units, seed order 1203, 1204, 1205. Positive paired gains
indicate that the joint gate reduced MAE relative to its comparator.
"""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path

os.umask(0o077)
for name in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[name] = "1"
import numpy as np

HERE = Path(__file__).resolve().parent
SEEDS = (1203, 1204, 1205)
BOOT = 5000
BOOT_SEED = 181223
N = 6877
TOL = 5.e-5


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(z):
    value = z["digest"].item()
    return value.decode("ascii") if isinstance(value, bytes) else str(value)


def read_inputs(root, prediction):
    review = root / "resiworld_review6_20261217" / "eicu" / "PRIVATE"
    bridge = root / "resiworld_p0_bridge_20261218" / "eicu" / "PRIVATE"
    with np.load(review / "external.npz", allow_pickle=False) as d:
        data = {k: d[k] for k in ("sp", "s_site", "sy", "st", "archive", "unseen_map", "unseen_all")}
        with np.load(bridge / "inputs.npz", allow_pickle=False) as z:
            require(np.array_equal(z["x"], d["sx"]) and np.array_equal(z["a"], d["sa"]),
                    "Bridge input alignment mismatch")
            data["old"] = z["x"][:, -1, 9]
            data["new"] = z["new"]
            require(np.all(z["x"][:, -1, 33] == 0), "Unknown pre-origin dose")
        with np.load(review / "inputs.npz", allow_pickle=False) as z:
            require(np.array_equal(z["x"][:N], d["sx"]) and np.array_equal(z["a"][:N], d["sa"]),
                    "Archived baseline input alignment mismatch")
    splits = np.load(review / "splits.npy", allow_pickle=False)
    require(splits[0] == N == len(data["sp"]) and data["sy"].shape == (N, 8, 2),
            "Wrong eICU panel")
    data["counts"] = np.load(bridge / "counts.npy", allow_pickle=False)
    require(data["counts"].shape == (N,) and (data["counts"] >= 0).all(), "Replay counts mismatch")
    sha = hashlib.sha256((bridge / "inputs.npz").read_bytes()).hexdigest()
    pred = {}
    with np.load(prediction, allow_pickle=False) as z:
        require(digest(z) == sha, "Input digest mismatch for current run")
        for key in ("full", "single", "no_score", "joint"):
            pred[key] = z[key].astype(float)
    with np.load(bridge / "output.npz", allow_pickle=False) as z:
        require(digest(z) == sha, "Input digest mismatch for archived run")
        ref = z["full_recorded"].astype(float)
        for key in ("prior", "fixed"):
            pred[key] = z[key + "_recorded"].astype(float)
    with np.load(review / "out.npz", allow_pickle=False) as z:
        for key, name in (("M2", "original"), ("GRU", "GRU"), ("EHR", "EHR")):
            require(z[key].shape == (len(SEEDS), splits[-1], 5), "Baseline archive dimensions changed")
            pred[name] = z[key][:, :N].astype(float)
    for name, values in pred.items():
        width = 5 if name in ("original", "GRU", "EHR") else 8
        require(values.shape == (len(SEEDS), N, width) and np.isfinite(values).all(),
                "Invalid predictions for " + name)
    require(ref.shape == pred["full"].shape, "Archived full panel dimensions changed")
    replay = float(abs(pred["full"] - ref).max())
    require(replay <= TOL, f"Full replay discrepancy {replay:.8g} exceeds {TOL:g} standardized units")
    return data, pred, ref, replay


def subsets(d):
    old, new = d["old"], d["new"]
    require(new.shape == old.shape == (N,) and np.isfinite(new).all() and np.isfinite(old).all(),
            "Dose data changed")
    masks = dict(all=np.ones(N, bool), fresh_all10=d["unseen_all"].astype(bool),
                 fresh_map17=d["unseen_map"].astype(bool), new_patient=d["archive"] == "new",
                 reduced=(new > 0) & (new < old), stopped=(old > 0) & (new == 0),
                 history=d["counts"] > 0, none=d["counts"] == 0, stopped_type=d["st"] == 2)
    require(not (masks["reduced"] & masks["stopped"]).any(), "Exact dose groups overlap")
    require(not (masks["fresh_all10"] & ~masks["fresh_map17"]).any(), "Site group nesting mismatch")
    expected = {"all": (49, 709, 6877), "fresh_all10": (10, 39, 193), "fresh_map17": (17, 61, 360),
                "new_patient": (42, 340, 2843), "reduced": (41, 541, 3488),
                "stopped": (35, 353, 559), "stopped_type": (35, 362, 597)}
    for k, (h, p, n) in expected.items():
        m = masks[k]
        require((len(np.unique(d["s_site"][m])), len(np.unique(d["sp"][m])), m.sum()) == (h, p, n),
                "Cohort changed for " + k)
    return masks


def patient_losses(pred, mask, y, pid, site, early=False):
    times = slice(0, 2) if early else slice(3, 8)
    use = mask & np.isfinite(y[:, times]).any(axis=1)
    target = y[use, times]
    ids, first, idx, counts = np.unique(pid[use], return_index=True, return_inverse=True, return_counts=True)
    hospital = site[use][first]
    require(len(ids) > 1 and np.array_equal(hospital[idx], site[use]), "Patient/site grouping mismatch")
    meta = dict(hospitals=len(np.unique(hospital)), patients=len(ids), events=int(use.sum()),
                observed_slots=int(np.isfinite(target).sum()))
    losses = {}
    for k, z in pred.items():
        if early and z.shape[-1] != 8:
            continue
        v = z[:, use, times] if z.shape[-1] == 8 else z[:, use]
        stack = np.concatenate((v.mean(axis=0, keepdims=True), v), axis=0)
        # Both arrays use (MAP - 75) / 15. Offset cancels in the absolute error.
        err = np.nanmean(abs(stack - target) * 15., axis=-1)
        losses[k] = np.column_stack([np.bincount(idx, weights=row) / counts for row in err])
    return meta, hospital, losses


def summarize(values, site):
    # Retain every patient at each sampled hospital, including multiplicities.
    # One set of cluster draws applies to all methods within a panel.
    _, idx, sizes = np.unique(site, return_inverse=True, return_counts=True)
    h = len(sizes)
    require(h > 1 and np.isfinite(values).all(), "Cannot bootstrap this panel")
    totals = np.column_stack([np.bincount(idx, weights=col) for col in values[:, :, 0].T])
    draws = np.random.default_rng(BOOT_SEED).multinomial(h, np.full(h, 1/h), size=BOOT)
    lower, upper = np.quantile((draws @ totals) / (draws @ sizes)[:, None], [.025, .975], axis=0)
    avg = values.mean(0)
    return [dict(estimate=float(z[0]), site_lo=float(lower[i]), site_hi=float(upper[i]),
                 **{f"seed{s}": float(v) for s, v in zip(SEEDS, z[1:])}) for i, z in enumerate(avg)]


def score(data, pred, ref, replay):
    masks = subsets(data)
    y = data["sy"][:, :, 1].astype(float)
    require(not np.isinf(y).any() and np.isfinite(y[:, 3:]).any(1).all(), "Invalid MAP targets")
    metrics, pairs = [], []
    references = dict(original=8.89229721724926, GRU=8.87999474781315, EHR=8.964843816996792,
                      archived_full=8.85299530384953)
    for group, mask in masks.items():
        for window in (["late", "early"] if group == "all" else ["late"]):
            meta, hospital, losses = patient_losses(pred, mask, y, data["sp"], data["s_site"], window == "early")
            meta = dict(group=group, window=window, **meta)
            if group == "all" and window == "late":
                require(meta["observed_slots"] == 33661, "MAP availability changed")
                _, _, old = patient_losses({"archived_full": ref}, mask, y, data["sp"], data["s_site"])
                for name, expected in references.items():
                    require(abs((losses | old)[name][:, 0].mean() - expected) < 1.e-7,
                            "Failed reproduction for " + name)
            comps = [k for k in losses if k != "joint"]
            values = [*losses.values(), *(losses[k] - losses["joint"] for k in comps)]
            stats = summarize(np.stack(values, axis=1), hospital)
            for k, s in zip(losses, stats):
                metrics.append(dict(**meta, model=k, **s))
            for k, s in zip(comps, stats[len(losses):]):
                base = losses[k][:, 0].mean()
                pairs.append(dict(**meta, model="joint", ref=k, **s, gain_pct=100*s["estimate"]/base))
    check = dict(bootstrap_draws=BOOT, bootstrap_seed=BOOT_SEED, bootstrap_unit="hospital",
                 seeds=list(SEEDS), intervals="95% pointwise percentile, conditional on frozen models",
                 target="MAP in mmHg, recorded dose trajectory, no calibration",
                 metric="Ensemble first, mean observed absolute error per event, then per patient, then equal patients",
                 windows={"late": "2 to 4 h", "early": "30 and 60 min, observed, no censoring at redosing"},
                 differences="ref minus joint MAE, positive favors joint",
                 groups="Overlapping. reduced is 0 < new < old. stopped is new == 0 < old. stopped_type uses archived type 2.",
                 stopped_type_also_reduced=int((masks["stopped_type"] & masks["reduced"]).sum()),
                 selected_history_events=int(masks["history"].sum()), max_replay_error_standardized=replay,
                 tolerance_standardized=TOL, archived_alignment_verified=True, archive_mae_verified=True,
                 events=N, patients=len(np.unique(data["sp"])), hospitals=len(np.unique(data["s_site"])))
    return metrics, pairs, check


def write(out, metrics, pairs, check):
    out.mkdir(exist_ok=True, parents=True)
    for suffix, rows in (("metrics", metrics), ("pairs", pairs)):
        with (out / f"external_{suffix}.csv").open("w", newline="", encoding="utf8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
    with (out / "external_check.json").open("w", newline="\n", encoding="utf8") as f:
        json.dump(check, f, indent=2, allow_nan=False)
        f.write("\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=HERE.parent, help="Parent of the two archived study folders")
    parser.add_argument("--pred", type=Path, default=HERE / "private" / "external.npz")
    parser.add_argument("--out", type=Path, default=HERE / "results")
    args = parser.parse_args()
    write(args.out, *score(*read_inputs(args.root, args.pred)))
    print("External alignment, baseline verification and paired scoring completed.")


if __name__ == "__main__":
    main()
