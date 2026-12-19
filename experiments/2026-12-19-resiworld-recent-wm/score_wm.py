"""Score three-seed ensembles against the frozen Table 1 reference.

On the training host: python score_wm.py mimic sepsis
In the eICU workspace: python score_wm.py eicu sepsis
Only aggregate CSVs are written. The two eICU panels deliberately overlap.
"""
import argparse
import csv
import hashlib
import os
from pathlib import Path
import sys

for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "1"
os.umask(0o077)
sys.dont_write_bytecode = True
import numpy as np

D = Path(__file__).resolve().parent
ROOT = D.parent
SEEDS = (1203, 1204, 1205)
MODELS = {"sepsis": "SepsisAgent-WM", "hisar": "HiSAR", "hisar_roll": "HiSAR-FT", "dreamer": "medDreamer"}
FIELDS = ("endpoint", "model", "events", "patients", "observed_slots", "cluster",
          "clusters", "draws", "mae", "lo95", "hi95", "gain_mmHg", "gain_lo95", "gain_hi95")
# Table 1 clinical_matched_scores.csv: (events, patients, observations, clusters),
# random seed for paired bootstrap, (ResiWorld MAE, lower and upper 95% bounds).
REFERENCE = {
    "mimic_new": ((6679, 1420, 7101, 1420), 20261218,
                  (7.0180711287805835, 6.756359406833273, 7.2840758728959205)),
    "mimic_late": ((22789, 1707, 66671, 1707), 181206,
                   (8.055463605228919, 7.8564759605287025, 8.260251327490854)),
    "eicu_common": ((6712, 690, 33000, 48), 181223,
                    (8.22484497781291, 7.739688075280697, 9.029040425519243)),
    "eicu_late": ((6877, 709, 33661, 49), 181223,
                  (8.852995303849537, 8.361683092975268, 9.656572687386682)),
}


def check(condition, message):
    if not condition:
        raise ValueError(message)


def evaluate(endpoint, label, pid, site, y, rw, model):
    """Same event -> patient -> cohort reductions as paired_mae.py."""
    expected, boot_seed, reference = REFERENCE[endpoint]
    y = np.asarray(y, dtype=np.float64)
    valid = np.isfinite(y)
    ids, first, inv, n = np.unique(pid, return_index=True, return_inverse=True, return_counts=True)
    units = ids if site is None else site[first]
    if site is not None:
        check(np.array_equal(units[inv], site), "Hospital mismatch within patient")
    _, group, counts = np.unique(units, return_inverse=True, return_counts=True)
    sizes = (len(pid), len(ids), int(valid.sum()), len(counts))
    check(sizes == expected, f"{endpoint}: got {sizes}, expected {expected}")
    check(valid.any(axis=1).all(), "Missing all targets for one or more events")
    losses = []
    for z in (rw, model):
        check(z.shape == y.shape and np.isfinite(z[valid]).all(), "Invalid predicted MAP")
        per_event = np.where(valid, np.abs(z-y)*15., 0.).sum(1) / valid.sum(1)
        losses.append(np.bincount(inv, weights=per_event) / n)
    loss = np.column_stack(losses)
    point = loss.mean(0)
    # Resample whole hospitals in eICU, all patients equally weighted within each draw.
    blocks = np.column_stack([np.bincount(group, weights=v) for v in loss.T])
    rng = np.random.default_rng(boot_seed)
    samples = []
    m = len(counts)
    for _ in range(20):
        draws = rng.multinomial(m, np.full(m, 1/m), size=250)
        samples.append((draws @ blocks) / (draws @ counts)[:, None])
    sample = np.vstack(samples)
    rows = []
    for j, name in enumerate(("ResiWorld", label)):
        lo, hi = np.quantile(sample[:, j], [.025, .975])
        dl, dh = np.quantile(sample[:, j] - sample[:, 0], [.025, .975])
        if j == 0:
            np.testing.assert_allclose((point[0], lo, hi), reference, rtol=0, atol=1.e-6,
                                       err_msg=f"{endpoint}: ResiWorld MAE/CI mismatch")
        rows.append(dict(endpoint=endpoint, model=name, events=sizes[0], patients=sizes[1],
                         observed_slots=sizes[2], cluster="patient" if site is None else "hospital",
                         clusters=sizes[3], draws=len(sample), mae=point[j], lo95=lo, hi95=hi,
                         gain_mmHg=point[j]-point[0], gain_lo95=dl, gain_hi95=dh))
        print(f"{endpoint} {name} MAE {point[j]:.6f} [{lo:.6f}, {hi:.6f}] "
              f"minus ResiWorld {point[j]-point[0]:+.6f} [{dl:.6f}, {dh:.6f}]", flush=True)
    return rows


def prediction(tag, key, digest=None):
    """Average the MAP channel across fits before evaluating any absolute errors."""
    ext = key == "eicu"
    n = 6877 if ext else 23060
    filename = "external.npz" if ext else "forecast.npz"
    parts = []
    for seed in SEEDS:
        path = D / "private" / f"{tag}_{seed}" / filename
        with np.load(path, allow_pickle=False) as z:
            if ext:
                check(z["source"].item() == digest, f"eICU input digest mismatch: {tag}/{seed}")
            a = z[key]
            check(a.shape == (n, 8, 2) and np.isfinite(a).all(),
                  f"Expected finite HR/MAP predictions for {tag}/{seed}/{key}")
            parts.append(a[:, :, 1].astype(np.float64))
    return np.stack(parts).mean(axis=0)


def early_panel(events, evidence):
    f = ROOT / "resiworld_native_wm_20261219/private/rw_early.npz"
    if f.exists():
        with np.load(f) as z:
            return tuple(z[k] for k in ("idx", "p", "good", "y", "new"))
    # Fallback for hosts without the old early forecast cache. Recreate only
    # the held-dose reference from frozen heads, without pair-matching files.
    print("Reconstructing the early ResiWorld reference in memory", flush=True)
    sys.path.insert(0, str(ROOT / "resiworld_p0_bridge_20261218/clinical"))
    import clinical as cl
    ix, x, recorded, y, pid, ll, obs = cl.load_events(events, evidence / "private")
    info, raw, _ = cl.load_origin(ROOT / "resiworld_p0_feedback_20261216/pred_reserved.npz",
                                  pid, x, recorded, y)
    next_action = np.minimum(info[:, 3], info[:, 4])
    aligned = ((raw[:, 33] == 0) & (np.abs(info[:, 0] - raw[:, 9]) < 1.e-5)
               & (raw[:, 17] > 0) & (raw[:, 18] < 2/24))
    good = obs[:, :2] & (info[:, 6:8] < next_action[:, None] - 1.e-6) & aligned[:, None]
    keep = good.any(1)
    plans = cl.schedules(x, recorded, info[:, 1])
    pred = cl.infer(evidence, events, ix, x, ll,
                    {k: plans[k] for k in ("hold", "stop", "new", "recorded")}, {})
    return keep, pid[keep], good[keep], (y[keep, :2]-75)/15, (pred["full_new"][:, keep, :2]-75)/15


def mimic(tag):
    # No matched-pair metadata or other baseline checkpoints are needed.
    events = ROOT / "resiworld_paths_20261218/clinical/private"
    evidence = ROOT / "resiworld_evidence_20261218"
    with np.load(events / "events.npz") as z:
        test = z["part"] == 2
        check(test.sum() == 23060, "MIMIC split mismatch")
        pid, y, x = z["pid"][test], z["y"][test], z["x"][test]
    ii, p, good, early_y, ref = early_panel(events, evidence)
    check(ii.dtype == bool and ii.shape == pid.shape and np.array_equal(pid[ii], p),
          "Early panel order mismatch")
    check(good.dtype == bool and good.shape == (6679, 2) and ref.shape == (3, 6679, 2),
          "Early target/seed layout mismatch")
    check(np.allclose(early_y[good], y[ii, :2][good], rtol=0, atol=1.e-5), "Early target mismatch")
    new = prediction(tag, "new")[ii, :2]
    rows = evaluate("mimic_new", MODELS[tag], p, None, np.where(good, early_y, np.nan),
                    ref.astype(float).mean(0), new)
    # events.npz stores a 9-channel subview of history34; column 8 maps to column 33.
    check(x.shape == (23060, 48, 9), "Unexpected event history channels")
    keep = (x[:, -1, 8] == 0) & np.isfinite(y[:, 3:]).any(1)
    late = []
    for seed in SEEDS:
        with np.load(evidence / "private" / f"pred{seed}.npz") as z:
            mu = z["full_mu"][test, :, 3:].astype(float)
            w = z["full_w"][test].astype(float)
        check(w.shape == (23060, 4) and mu.shape == (23060, 4, 5)
              and np.allclose(w.sum(1), 1., rtol=0, atol=2.e-5), "Invalid reference weights")
        late.append((mu * w[..., None]).sum(1))
    recorded = prediction(tag, "mimic")[keep, 3:]
    rows += evaluate("mimic_late", MODELS[tag], pid[keep], None, y[keep, 3:],
                     np.stack(late).mean(0)[keep], recorded)
    return rows


def eicu(tag):
    box = ROOT / "resiworld_p0_bridge_20261218/eicu/PRIVATE"
    old = ROOT / "resiworld_review6_20261217/eicu/PRIVATE"
    digest = hashlib.sha256((box / "inputs.npz").read_bytes()).hexdigest()
    with np.load(old / "external.npz") as orig, np.load(box / "inputs.npz") as src:
        x = src["x"]
        check(np.array_equal(orig["sx"], x) and np.array_equal(orig["sa"], src["a"]),
              "eICU source order or treatment mismatch")
        pid, site, y = orig["sp"], orig["s_site"], orig["sy"][:, 3:, 1]
    with np.load(box / "output.npz") as src:
        check(src["digest"].item() == digest, "ResiWorld eICU input mismatch")
        rw = src["full_recorded"].astype(float)
    check(rw.shape in ((3, 6877, 8), (3, 6877, 5)), "Unexpected eICU reference panel")
    rw = rw[:, :, -5:].mean(0)
    pred = prediction(tag, "eicu", digest)[:, 3:]
    common = x[:, -1, 17] > 0
    rows = evaluate("eicu_common", MODELS[tag], pid[common], site[common], y[common],
                    rw[common], pred[common])
    rows += evaluate("eicu_late", MODELS[tag], pid, site, y, rw, pred)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cohort", choices=("mimic", "eicu"))
    parser.add_argument("tag", choices=MODELS)
    args = parser.parse_args()
    rows = (mimic if args.cohort == "mimic" else eicu)(args.tag)
    target = D / "results" / f"{args.tag}_{args.cohort}.csv"
    target.parent.mkdir(exist_ok=True)
    temp = target.with_suffix(f".{os.getpid()}.tmp")
    with temp.open("w", encoding="utf-8", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=FIELDS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    temp.replace(target)
    print(f"Wrote {target.name}. ResiWorld MAEs and intervals verified.", flush=True)


if __name__ == "__main__":
    main()
