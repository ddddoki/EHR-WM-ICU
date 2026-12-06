"""Recompute equal-coverage comparisons from locally held patient-grouped predictions.

NPZ inputs contain patient, family, y and model-name arrays. Each model array
is (seeds, rows) of calibrated probabilities for the recovery-slow mechanism.
The caller retains row-level inputs. This program writes aggregate metrics only.
"""
import argparse
import json
import numpy as np


def panel(path, names):
    with np.load(path, allow_pickle=False) as data:
        pid, inverse = np.unique(data["patient"], return_inverse=True)
        y = data["y"]
        family = data["family"]
        ordinary = family == "ordinary"
        equiv = family == "equivalent"
        assert np.all(ordinary ^ equiv) and np.all(np.isin(y, [0, 1]))
        prob = []
        for name in names:
            z = data[name]
            assert z.ndim == 2 and z.shape[1] == len(y)
            assert np.isfinite(z).all() and np.all((z >= 0) & (z <= 1))
            prob.append(z.mean(axis=0))
    confidence = np.stack([np.maximum(z, 1-z) for z in prob]).astype(float)
    ordinary_patients = inverse[ordinary]
    equiv_patients = inverse[equiv]
    for ix in (ordinary_patients, equiv_patients):
        counts = np.bincount(ix, minlength=len(pid))
        assert counts.min() == counts.max() and counts.min() > 0
    return dict(patient=pid, ordinary=confidence[:, ordinary], equiv=confidence[:, equiv],
                correct=(np.stack(prob)[:, ordinary] >= .5) == y[ordinary],
                op=ordinary_patients, ep=equiv_patients)


def tail_cutoffs(data, cap):
    ordered = []
    for score in data["equiv"]:
        levels, inv = np.unique(score, return_inverse=True)
        ordered.append((levels[::-1], len(levels)-1-inv))

    def fit(multiplicity):
        thresholds = []
        for levels, index in ordered:
            weights = np.bincount(index, weights=multiplicity[data["ep"]], minlength=len(levels))
            seen = weights > 0
            values = levels[seen]
            j = weights[seen].cumsum().searchsorted(cap, side="right")
            if j == 0:
                t = np.nextafter(values[0], np.inf)
            elif j == len(values):
                t = values[-1]
            else:
                t = .5*(values[j-1]+values[j])
            thresholds.append(t)
        return np.array(thresholds)
    return fit


def run(test, names, cap, calibration=None, draws=5000):
    reference = test if calibration is None else calibration
    if calibration is not None:
        assert not np.intersect1d(test["patient"], calibration["patient"]).size
    if not 0 <= cap <= len(reference["ep"]):
        raise ValueError("cap must be an attainable range of row counts")
    fit = tail_cutoffs(reference, cap)
    cutoff = fit(np.ones(len(reference["patient"]), int))
    high = test["ordinary"] >= cutoff[:, None]
    eq = test["equiv"] >= cutoff[:, None]
    right = high & test["correct"]
    counts = right.sum(axis=1)
    rng = np.random.default_rng(1203)

    def weights(data):
        n = len(data["patient"])
        return [np.bincount(rng.integers(n, size=n), minlength=n) for _ in range(draws)]

    wt = weights(test)
    wr = wt if calibration is None else weights(calibration)
    bootstrap = []
    for a, b in zip(wr, wt):
        selected = test["ordinary"] >= fit(a)[:, None]
        bootstrap.append((selected & test["correct"]) @ b[test["op"]])
    boot = np.stack(bootstrap)
    return dict(patients=len(test["patient"]), ordinary_rows=len(test["op"]), equivalent_rows=len(test["ep"]),
                rows={name:dict(threshold=float(cutoff[i]), equivalent_high=int(eq[i].sum()),
                                correct=int(counts[i]), wrong=int(high[i].sum()-counts[i]))
                      for i,name in enumerate(names)},
                paired_correct_differences={f"{b} minus {a}": dict(value=int(counts[j]-counts[i]),
                    ci95=np.percentile(boot[:,j]-boot[:,i], [2.5,97.5]).tolist())
                    for j,b in enumerate(names) for i,a in enumerate(names[:j])})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("test")
    parser.add_argument("--models", nargs="+", required=True)
    parser.add_argument("--cap", type=int, required=True, help="maximum high-confidence equivalent rows in the threshold-setting panel")
    parser.add_argument("--calibration", help="optional separate threshold-setting panel")
    args = parser.parse_args()
    result = run(panel(args.test, args.models), args.models, args.cap,
                 panel(args.calibration, args.models) if args.calibration else None)
    print(json.dumps(result, indent=2, allow_nan=False))
