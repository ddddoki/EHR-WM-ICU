"""P0-3. Recreate the original restricted cohort; keep event clocks in memory only."""
import os
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

sys.dont_write_bytecode = True
for key in ("MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[key] = "2"
import numpy as np

BASE = Path(__file__).resolve().parents[2]
AUDIT = Path(os.environ.get("RESI_AUDIT_CODE", BASE / "resiworld_review6_20261217" / "audit"))
sys.path.insert(0, str(AUDIT))
import audit_sensitivity as original


def reconstruct():
    all_events = original.matched()
    events = all_events.iloc[:3806].copy()
    assert events.real.all() and events.p.nunique() == 1126
    # The audit's historical read-only DuckDB query may create a spill directory.
    # Keep that directory inside the existing restricted archive.
    with TemporaryDirectory(dir=original.ARC / "PRIVATE") as td:
        original.HERE = Path(td)
        meds, obs = original.timelines(events)
    values, rules = original.features(events, meds, obs)
    stop = []
    clocks = []
    for r in events.itertuples():
        rt, rv = meds[r.stay]
        k = rt.searchsorted(r.t, side="right")
        changes = np.flatnonzero((np.abs(np.diff(rv[k:], axis=0)) > original.EPS).any(axis=1))
        change = rt[k+changes[0]] if len(changes) else np.inf
        end = min(r.until, change)
        stop.append(end >= r.t + 4)
        # Use original absolute-hour boundaries for the bins, to preserve equality at boundaries.
        limits = r.t + np.arange(9)/2
        for t, _ in obs[r.Index]:
            if r.t <= t < limits[-1]:
                clocks.append((r.Index, limits.searchsorted(t, side="right")-1, (t-r.t)*60, t < end))
    stable = np.array(stop)
    np.testing.assert_array_equal(stable, rules[4]["strict"])
    baseline = np.isfinite(values[:, 0])
    full = (events.until >= events.t+4).to_numpy()
    pat = np.unique(events.p, return_inverse=True)[1]
    i, b, t, live = np.asarray(clocks, dtype=float).T
    i, b, live = i.astype(int), b.astype(int), live.astype(bool)
    filled = np.zeros((len(events),8), bool)
    filled[i,b] = True
    np.testing.assert_array_equal(filled, np.isfinite(values[:,1:]))
    readiness = baseline & (filled[:,4:].sum(1)>=2)
    strict = readiness & (filled[:,:2].sum(1)==2) & stable
    relaxed = readiness & (filled[:,:2].sum(1)>=1) & stable
    np.testing.assert_array_equal(strict, (events.status=="observed").to_numpy())
    assert len(stable)==3806 and stable.sum()==464 and full.sum()==3792
    assert strict.sum()==17 and relaxed.sum()==443 and (baseline & stable).sum()==463
    assert (strict & (values[:,0]-np.min(values[:,1:3],axis=1)>=14)).sum()==2
    assert np.all(live[stable[i]])
    print("Verified counts for 3806 reduction clocks, 1126 patients, 464 stable, 17 strict, 443 relaxed.", flush=True)
    return pat, stable, baseline, full, i, b, t, live


if __name__ == "__main__":
    reconstruct()
