"""Reconstruct event-relative eICU history on the exact earlier eICU extension panel."""
from collections import defaultdict
from pathlib import Path
import json
import os
import sys

os.umask(0o077)
sys.dont_write_bytecode = True
os.environ.update(OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", OMP_NUM_THREADS="1")
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OLD = ROOT / "resiworld_review6_20261217/eicu"
EVIDENCE = ROOT / "resiworld_evidence_20261218"
P = HERE / "PRIVATE"
sys.path[:0] = [str(OLD), str(EVIDENCE)]
from evidence import kernel, design, rowmed


def replay(mt, dt, mp, dp, fit):
    """Same score as evidence.py, with all three fitted quantities fixed to MIMIC."""
    N = len(mp)-1
    mt = mt.astype(float)
    dt = dt.astype(float)
    ir = np.repeat(np.arange(N), np.diff(mp))
    jr = np.repeat(np.arange(N), np.diff(dp))
    t, ma, v, src = mt.T
    u, old, new = dt[:, :3].T
    assert (ma < 0).all() and (ma >= t-1.e-4).all()
    assert (dt[:, 6] < 0).all() and (dt[:, 6] >= u-1.e-4).all()
    te, ue = t + ir * 2000, u + jr * 2000
    assert (np.diff(te) > 0).all() and (np.diff(ue) > 0).all()
    gap = np.diff(t)
    stable = (np.diff(ir) == 0) & (np.diff(src) == 0) & (gap >= 5) & (gap <= 100)
    stable &= np.searchsorted(ue, te[1:], "right") == np.searchsorted(ue, te[:-1]-20, "left")
    ii = np.flatnonzero(stable) + 1
    coef = np.array(fit["stable_drift"])
    pop = fit["noise_pool"]
    gain = fit["log_dose_gain"]
    A = design(v[ii-1], t[ii]-t[ii-1], src[ii] == 2)
    counts, mad = rowmed(abs(v[ii]-v[ii-1]-A@coef), ir[ii], N)
    sigma = np.sqrt((counts*(mad/.67449).clip(3, 24)**2+4*pop**2)/(counts+4)).clip(4, 22)
    pre = np.clip(np.searchsorted(te, ue, "left")-1, 0, len(te)-1)
    end = np.minimum(ue+120, np.r_[ue[1:], np.inf]-.001)
    post = np.clip(np.searchsorted(te, end, "right")-1, 0, len(te)-1)
    good = (ir[pre] == jr) & (ir[post] == jr) & (src[pre] == src[post])
    good &= (ue-te[pre] > 0) & (ue-te[pre] <= 90) & (te[post]-ue >= 10) & (te[post] <= end)
    good &= (np.r_[-np.inf, ue[:-1]] < te[pre]) & (dt[:, 5] == 0)
    good &= (abs(new-old) > 1.e-5) & (np.maximum(new, old) <= 15) & (np.minimum(new, old) >= 0)
    j = np.flatnonzero(good)
    r, x, y = jr[j], pre[j], post[j]
    lag = t[y] - u[j]
    du = np.log1p(new[j]) - np.log1p(old[j])
    correction = design(v[x], t[y]-t[x], src[x] == 2) @ coef
    residual = (v[y]-v[x]-correction).clip(-60, 60)
    timed = kernel(lag) * du[:, None]
    err = (residual[:, None] - timed*gain) / sigma[r, None]
    ll = -2.5*np.log1p(err**2/2)
    ll -= ll.mean(1, keepdims=True)
    merit = np.ptp(timed, axis=1) / sigma[r] * np.exp(u[j]/480)
    ok = ((abs(new[j]-old[j]) >= .10) & (lag >= 15) & (u[j]-t[x] <= 75)
          & (np.ptp(timed, axis=1) >= .012))
    sel = np.zeros(len(r), bool)
    n = np.zeros(N, int)
    used = np.zeros(len(te), bool)
    for a in np.argsort(-merit, kind="stable"):
        if ok[a] and n[r[a]] < 4 and not used[x[a]] and not used[y[a]]:
            sel[a] = True
            used[x[a]] = used[y[a]] = True
            n[r[a]] += 1
    pooled = np.zeros((N, 4))
    np.add.at(pooled, r[sel], ll[sel] * np.exp(u[j][sel, None]/720))
    return pooled.clip(-4, 4).astype("f"), n


def extract(data):
    import cohort
    from hist_build import build, timeline
    # cohort.setup uses a relative read-only path to the frozen medication database.
    cwd = Path.cwd()
    try:
        os.chdir(OLD)
        db = cohort.setup()
    finally:
        os.chdir(cwd)
    db.execute("set threads=1")
    db.execute("create temp table panel as select * from chosen where pid in (select unnest(?))",
               [np.unique(data["sp"]).tolist()])
    roster = db.execute("select sid,pid,site,cutoff from panel order by sid").fetchall()
    assert len(roster) == 709
    observations = defaultdict(list)
    meds = defaultdict(list)
    for sid, t, hr, mp in db.execute("""select sid,t,hr_value,map_value from observations
                join panel on sid=stay_id where t>=0 and t<=cutoff order by sid,t""").fetchall():
        for key, val in (("hr", hr), ("map", mp)):
            if val is not None and np.isfinite(val):
                observations[sid].append((key, t/60, t/60, val, 2))
    for sid, drug, t, dose, end in db.execute("""select sid,family,t,rate,least(until_t,cutoff)
            from spans join panel using(sid) where t<cutoff and rate>0 and until_t-t<=360
            order by sid,t""").fetchall():
        meds[sid].append((t/60, t/60, end/60, drug, dose,
                          "mcg/kg/min" if drug == cohort.DRUGS[0] else "other"))
    db.close()
    print("Read panel history", len(roster), flush=True)
    mt, dt, new = [], [], []
    k = 0
    for sid, pid, site, cutoff in roster:
        obs, drugs = observations.pop(sid), meds.pop(sid)
        _, _, _, x, a, y, typ, h = build(cutoff/60, obs, drugs, return_origins=True)
        good = (typ < 3) & (h*60+255 < cutoff-1.e-6) & np.isfinite(y[:, 3:, 1]).any(1)
        m = int(good.sum())
        ix = slice(k, k+m)
        assert m > 0 and (data["sp"][ix] == pid).all() and (data["s_site"][ix] == site).all()
        assert np.array_equal(data["st"][ix], typ[good])
        assert np.array_equal(data["sy"][ix], y[good], equal_nan=True)
        assert np.allclose(data["sa"][ix], a[good], atol=1.e-6)
        # Additional vital signs stay frozen from the archived feature cache.
        cols = [*range(6), *range(9, 21), 33]
        assert np.allclose(x[good][:, :, cols], data["sx"][ix][:, :, cols], atol=1.e-6)
        k += m
        t, rv = timeline(drugs, False)
        assert not rv[:, 2].any()
        other = {q for st, _, en, drug, _, _ in drugs if drug != cohort.DRUGS[0] for q in (st, en)}
        co = np.array([q in other for q in t])
        changed = (abs(np.diff(rv[:, 0])) > 1.e-5) | co
        d = np.column_stack([t, rv[:-1, 0], rv[1:, 0], rv[:-1, 1], rv[1:, 1], co, t])[changed]
        v = np.array([(tm, tm, val, 2) for key, tm, _, val, _ in obs if key == "map"]).reshape(-1, 4)
        for tm in h[good]:
            new.append(rv[np.searchsorted(t, tm, "right"), 0])
            for z, columns, buf in ((v, [0, 1], mt), (d, [0, 6], dt)):
                history = z[(z[:, 0] >= tm-12-1.e-9) & (z[:, 0] < tm)].copy()
                history[:, columns] = np.maximum((history[:, columns]-tm)*60, -720)
                buf.append(history.astype("f"))
    assert k == len(data["sp"]) == 6877
    def ptr(rows):
        return np.r_[0, np.cumsum([len(r) for r in rows])]
    return np.concatenate(mt), np.concatenate(dt), ptr(mt), ptr(dt), np.array(new, dtype="f")


if __name__ == "__main__":
    P.mkdir(mode=0o700, exist_ok=True)
    data = dict(np.load(OLD / "PRIVATE/external.npz"))
    mt, dt, mp, dp, new = extract(data)
    fit = json.loads((EVIDENCE / "evidence_summary.json").read_text())
    ll, n = replay(mt, dt, mp, dp, fit)
    assert np.isfinite(ll).all() and (ll[n == 0] == 0).all()
    assert np.isfinite(new).all() and (new >= 0).all()
    assert np.allclose(new[data["st"] == 2], 0, atol=1.e-5)
    np.savez_compressed(P / "inputs.npz", x=data["sx"], a=data["sa"], ll=ll, new=new)
    np.save(P / "counts.npy", n)
    print("Frozen rows", len(new), "selected historical contrasts", n.sum(), "nonempty", (n>0).sum())
