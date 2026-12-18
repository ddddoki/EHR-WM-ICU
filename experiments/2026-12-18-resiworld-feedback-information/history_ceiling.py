"""Optimistic discrimination bound on synthetic histories with MIMIC training designs."""
import csv, os, sys
from pathlib import Path
import numpy as np
import torch as t

HERE = Path(__file__).resolve().parent
ROOT = Path(os.environ.get("RESIWORLD_ROOT", HERE.parent))
sys.path[:0] = [str(ROOT / f"resiworld_{p}_20261218") for p in ("clinical_gate", "paths")]
import clinical_gate as cg
from scenarios import bank


def simulate(u, param, step=.5):
    # Initial equilibrium. The input is the change in the log-dose level
    # relative to its initial value, expressed in standardised MAP units.
    r, tau, g, k, delay = param[:, :5].T
    d = y = c = t.zeros_like(r)
    out = []
    def f(d, y, c):
        return (a-d)/r, (g*d-y+c)/tau, (k*(-y).relu()-c)/delay
    for a in u.T:
        for _ in range(round(30/step)):
            d1,y1,c1 = f(d,y,c)
            d2,y2,c2 = f(d+d1*(step/2), y+y1*(step/2), c+c1*(step/2))
            d3,y3,c3 = f(d+d2*(step/2), y+y2*(step/2), c+c2*(step/2))
            d4,y4,c4 = f(d+d3*step,y+y3*step,c+c3*step)
            d = d+(step/6)*(d1+2*d2+2*d3+d4)
            y = y+(step/6)*(y1+2*y2+2*y3+y4)
            c = c+(step/6)*(c1+2*c2+2*c3+c4)
        out.append(y)
    return t.stack(out, 1)


@t.no_grad()
def main():
    rng = np.random.default_rng(1812117)
    rate, hist, _, par = bank("recent")
    np.testing.assert_array_equal(par[:64, [0,1,2,4,6]], par[64:, [0,1,2,4,6]])
    assert (par[:64,3] == 0).all() and (par[64:,3] > 0).all()
    p = cg.T(par).double()
    ck = simulate(cg.T(rate-1).expand(len(p),-1).double(), p)
    check = float((ck-cg.T(hist)).abs().max())
    print("bank error",check,flush=True)
    assert check < 1.e-5
    with np.load(cg.PRE/"events.npz") as z:
        use = (z["part"] == 0) & np.isfinite(z["y"][:,3:]).any(1)
        x = cg.T(z["x"][use])
        pid = z["pid"][use]
    assert len(x) == 42898
    # One nuisance draw per design shared across all 4/8 h and noise variants.
    j = rng.integers(64, size=len(x))
    pp = p[np.r_[j, j+64]]
    noise = cg.history(x)[3][:,0].double()
    du = cg.increments(x).double()
    seen = (x[:,:,7] > 0) & (x[:,:,5] > 0)
    rows = []
    for hours in (4, 8):
        l = 2*hours
        delta = du[:,-l:] * cg.GAIN
        # Unknown adjacent doses give zero increments, as in the deployed history branch.
        level = delta.cumsum(1).repeat(2,1)
        obs = seen[:,-l:]
        pred = simulate(level, pp)
        ix = np.r_[0:256, len(x):len(x)+256]
        err = float((simulate(level[ix],pp[ix],.25) - pred[ix]).abs().max())
        assert err < 1.e-5, err
        passive, feedback = pred.chunk(2)
        diff = feedback-passive
        gap = (diff*obs).norm(dim=1)
        dense_gap = diff.norm(dim=1)
        peak = delta.abs().amax(1)
        active = peak > 0
        high = t.quantile(peak[active], .75)
        groups = {"all":t.ones_like(active), "pulse":active, "no_pulse":~active,
                  "high":peak>=high, "any_down":delta.amin(1)<0,
                  "high_down":delta.amin(1)<=-high, "high_dense":(peak>=high)&(obs.sum(1)>=l//2)}
        for mult in (0.,.5,1.):
            def optimal(dist):
                # Known nuisance parameters, equal priors and independent Gaussian noise.
                if mult == 0.:return .5 + .5*(dist>1.e-11).double()
                return t.special.ndtr(dist/(2*mult*noise))
            acc, dense = optimal(gap), optimal(dense_gap)
            assert (acc[~active] == .5).all() and (acc[~obs.any(1)] == .5).all()
            assert (dense >= acc-1.e-10).all()
            for name,m in groups.items():
                if not m.any():continue
                people,idx,cnt = np.unique(pid[cg.arr(m)], return_inverse=True, return_counts=True)
                def avg(z):
                    return np.mean(np.bincount(idx, weights=cg.arr(z[m]).astype(float))/cnt)
                row = [hours,mult,name,int(m.sum()),len(people),avg(~active),avg(~obs.any(1)),
                       avg(gap<=1.e-11),avg(obs.sum(1)),float(high*15),avg(peak*15),avg(noise*15),
                       avg(gap*15),avg(acc),avg(dense),float(acc[m].mean()),err,check]
                rows.append(row)
                if name in ("all","high_down"): print(row,flush=True)
    dest = HERE/"results"/"history_ceiling.csv"
    dest.parent.mkdir(exist_ok=True)
    with dest.open("w",newline="") as f:
        w=csv.writer(f,lineterminator="\n")
        w.writerow("hours noise_multiplier group events patients no_pulse no_map indistinguishable observed_bins high_cut_mmHg peak_mmHg noise_scale_mmHg gap_norm_mmHg accuracy dense_accuracy event_accuracy solver_max_error bank_max_error".split())
        w.writerows(rows)


if __name__ == "__main__":
    main()
