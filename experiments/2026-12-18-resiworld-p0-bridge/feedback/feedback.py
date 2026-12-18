"""Equal-budget feedback identification in a dimensionless, one-sided cascade.

Run: python feedback.py  (Python 3.10+, NumPy >= 2, SciPy, SymPy)
No data inputs, network access, or accelerator required. Writes CSVs beside this file.
"""
from pathlib import Path
import csv
import os
import time

for var in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[var] = "1"
import numpy as np
from scipy.integrate import solve_ivp
from scipy.linalg import expm
from scipy.special import ndtr

OUT = Path(__file__).resolve().parent
SEED = 20261218
A = (1., .5, 1/7, 8/7, 1.)
B = (.7, .2, .25, .5, 1.)
FIXED = (1., 1/7, .5, 8/7, 1.)
NAMES = ("g", "rho", "tau", "k", "Tc")
DESIGNS = ("pp", "nn", "pn")
SD = (.001, .005, .02, .05)
T = np.arange(1, 33) / 8.
RATIOS = (.5, .9, .99, 1., 1.01, 1.1, 1.5, 2.)
CASES = {"negative_alias": (A, B), "fixed_swap": (A, FIXED)}
for ratio in RATIOS:
    CASES[f"ratio_{ratio:g}"] = (
        (1., .5, 1/7, 8/7, .5 * ratio),
        (1., 1/7, .5, 8/7, ratio / 7))


def save(file, rows):
    with (OUT / file).open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def symbolic():
    import sympy as sp
    s, g, r, t, k, c = sp.symbols("s g rho tau k Tc", positive=True)
    def pos(g,r,t,k,c):
        return g/((1+r*s)*(1+t*s))
    def neg(g,r,t,k,c):
        return g*(1+c*s)/((1+r*s)*((1+t*s)*(1+c*s)+k))
    p = (g,r,t,k,c)
    assert sp.cancel(1/neg(*p)-1/pos(*p)-k*(1+r*s)/(g*(1+c*s))) == 0
    assert sp.cancel(neg(g,r,t,k,r)-neg(g,t,r,k,t)) == 0
    scale = sp.symbols("q", positive=True)
    diff = 1/neg(g,r,t,k,scale*r)-1/neg(g,t,r,k,scale*t)
    assert sp.cancel(diff-k*(1-scale)*(r-t)*s/(g*(1+scale*r*s)*(1+scale*t*s))) == 0
    q = sp.Rational
    a = (1,q(1,2),q(1,7),q(8,7),1)
    b = (q(7,10),q(1,5),q(1,4),q(1,2),1)
    assert tuple(map(float,a)) == A and tuple(map(float,b)) == B
    assert sp.cancel(neg(*a)-neg(*b)) == 0 and sp.cancel(pos(*a)-pos(*b)) != 0
    assert sp.cancel(neg(*a)-14*(s+1)/((s+2)*(s+3)*(s+5))) == 0


def step(params, sign, ts=T):
    """Vectorized exact step response on each linear branch. k<=3 suffices here."""
    p = np.atleast_2d(params)
    g,r,t,k,c = (v[:,None] for v in p.T)
    if sign == "p":
        gap = r-t
        # Taylor limit for repeated poles.
        m = (r+t)/2
        near = np.abs(gap) < 1e-6*m
        return g*(1-np.where(near, (1+ts/m)*np.exp(-ts/m),
                            (r*np.exp(-ts/r)-t*np.exp(-ts/t))/np.where(near,1,gap)))
    a = 1/r
    b = (1/t+1/c)/2
    d2 = b*b-(1+k)/(t*c)
    den = (b-a)**2-d2
    near = np.abs(den) < 1e-6*(b*b+a*a)
    alpha = -(1/c-a)/t/np.where(near,1,den)
    beta = -1/(1+k)-alpha
    gamma = a*alpha+b*beta
    d = np.sqrt(np.abs(d2))
    z = d*ts
    # cosh, sinh for real poles. cos, sin for complex conjugates.
    co = np.where(d2>=0,np.cosh(z),np.cos(z))
    si = np.where(d2>=0,np.sinh(z),np.sin(z))/np.where(d==0,1,d)
    y = -g*(1/(1+k)+alpha*np.exp(-a*ts)
            + np.exp(-b*ts)*(beta*co+gamma*np.where(d==0,ts,si)))
    # Avoid partial-fraction cancellation if the drug and closed-loop poles coincide.
    for i in np.flatnonzero(near):
        gi,ri,ti,ki,ci = p[i]
        M = np.array([[-1/ri,0,0,-1/ri],[gi/ti,-1/ti,1/ti,0],
                      [0,-ki/ci,-1/ci,0],[0,0,0,0]])
        y[i] = expm(ts[:,None,None]*M)[:,1,3]
    return y


def direct(p, u, ts=T, init=(0.,0.,0.)):
    """Independent integration of original nonlinear ODE, including max()."""
    g,r,t,k,c = p
    def f(_, state):
        d,y,z = state
        return ((u-d)/r,(g*d-y+z)/t,(k*max(-y,0.)-z)/c)
    res = solve_ivp(f, (0.,ts[-1]),init,method="DOP853",t_eval=ts,
                    atol=1e-13,rtol=1e-12)
    assert res.success
    return res.y.T


def verify():
    symbolic()
    # Also exercise nontrivial crossings of y=0 with carry-over states.
    schedules = [(1.,), (-1.,), (1.,-1.,.5,-1.,0.,1.,-.5)]
    rows, estimates = [], []
    for name, pair in CASES.items():
        assert pair[0][1]>pair[0][2] and pair[1][1]<pair[1][2]
        for member, p in enumerate(pair):
            estimates.append(dict(case=name, member=member, **dict(zip(NAMES,p))))
        for inputs in schedules:
            ts = T if len(inputs)==1 else T[:8]
            paths, errors = [], []
            for p in pair:
                state = (0.,0.,0.)
                traj = []
                for u in inputs:
                    states = direct(p,u,ts,state)
                    traj.extend(states[:,1])
                    state = states[-1]
                paths.append(np.array(traj))
                if len(inputs)==1:
                    assert np.min(inputs[0]*paths[-1])>0
                    pred = step(p,"p" if inputs[0]>0 else "n")[0]
                    errors.append(np.max(np.abs(pred-paths[-1])))
                    assert errors[-1]<2e-10
            gap = np.abs(paths[0]-paths[1])
            if name=="ratio_1" or (name=="negative_alias" and inputs==(-1.,)):
                assert gap.max()<2e-10
            rows.append(dict(case=name, schedule={1.:"positive",-1.:"negative"}[inputs[0]]
                             if len(inputs)==1 else "switching",
                             max_ode_pair_gap=gap.max(), l2_ode_pair_gap=np.linalg.norm(gap),
                             max_formula_ode_error=max(errors,default="")))
    save("parameters.csv", estimates)
    save("ode_checks.csv",rows)
    print("Symbolic and ODE checks passed. Largest formula error:",
          max(r["max_formula_ode_error"] or 0 for r in rows))


def observe(pair, design, ts=T):
    return np.hstack([step(pair, s, ts) for s in design])


def known_pair():
    rows = []
    for name, pair in CASES.items():
        for design in DESIGNS:
            for n in (8,32):
                paths = observe(pair,design,T[32//n-1::32//n])
                d = np.linalg.norm(paths[0]-paths[1])
                if d < 1e-11:
                    d = 0.
                for sigma in SD:
                    rows.append(dict(case=name, design=design,n_per_run=n, sigma=sigma,
                                l2_gap=d, pair_error=ndtr(-d/(2*sigma))))
    save("known_pair.csv", rows)


# Bounded continuous, multi-start least squares. The same starts apply to all cases.
LOW = np.array([.4,.06,.06,.1,.06])
HIGH = np.array([1.6,1.3,1.3,3.,2.])
STARTS = np.array([[.88,.44,.12,1.,.35], [.88,.12,.44,1.,.35],
                   [.8,.31,.2,.6,.9], [.8,.2,.31,.6,.9],
                   [1.15,.65,.17,1.4,.85], [1.15,.17,.65,1.4,.85]])
TRIALS = 100
FIT_CASES = ("negative_alias", "ratio_1", "ratio_1.01", "ratio_1.1", "ratio_2")
FIT_NOISE = (0., .001, .02)


def fit(y, design):
    from scipy.optimize import least_squares
    def residual(x, jac=False):
        P = np.exp(x+np.vstack((np.zeros(5),np.eye(5)))*1e-5) if jac else np.exp(x)
        yhat = step(P,"n") if design=="nn" else observe(P,design)
        if not jac:
            return yhat[0]-y
        return ((yhat[1:]-yhat[0])/1e-5).T
    opts = []
    for x in STARTS:
        res = least_squares(residual, np.log(x), jac=lambda x: residual(x,True),
                            bounds=(np.log(LOW), np.log(HIGH)), max_nfev=250,
                            xtol=1e-9, ftol=1e-10, gtol=1e-11)
        opts.append((res.cost, np.exp(res.x), res.success))
    best = min(opts, key=lambda z:z[0])
    ties = [p for val,p,_ in opts if val-best[0] <= 1e-12+best[0]*1e-8]
    labels = set(int(p[2]>p[1]) for p in ties)
    return best[0],best[1],best[2],len(labels)>1


def benchmark(task):
    name,design,sigma,first,last = task
    truth = np.asarray(CASES[name])
    data = observe(truth, design)
    if np.max(abs(data[1]-data[0]))<1e-11:
        data[1]=data[0]  # exact aliases: do not let roundoff encode a member
    batch = []
    for trial in range(first,last):
        rng = np.random.default_rng([SEED,trial])
        # Share the random draw between members and designs, iid within a record.
        noises = rng.normal(size=64)
        members = []
        for member in (0,1):
            y = data[member]+sigma*noises
            if design=="nn":
                y = y.reshape(2,32).mean(axis=0)  # exact sufficient statistic
            cost,p,success,tie = fit(y,design)
            label = int(p[2]>p[1])
            rel = abs(p/truth[member]-1)
            members.append([.5 if tie else float(label!=member),
                            float(tie),float(not success),
                            np.sqrt(2*cost/y.size),*rel])
        batch.append(members)
    return name,design,sigma,batch


def experiment():
    from concurrent.futures import ProcessPoolExecutor
    tasks = [(case,d,sigma,i,min(i+5,n)) for case in FIT_CASES
             for d in ("pn","nn") for sigma in FIT_NOISE
             for n in [TRIALS if sigma else 1] for i in range(0,n,5)]
    records = {}
    with ProcessPoolExecutor(max_workers=min(os.cpu_count() or 1,6)) as pool:
        for name,design,sigma,data in pool.map(benchmark,tasks):
            records.setdefault((name,design,sigma),[]).extend(data)
    rows = []
    for (name,design,sigma),data in records.items():
        a = np.array(data)
        error = a[:,:,0].mean(axis=1)
        rel = a[:,:,4:].reshape(-1,5)
        row = dict(case=name, design=design, sigma=sigma,n_per_member=len(a),
                   error=error.mean(),
                   paired_mc_se=error.std(ddof=1)/np.sqrt(len(a)) if sigma else "",
                   tie_rate=a[:,:,1].mean(), maxeval_rate=a[:,:,2].mean(),
                   median_fit_rmse=np.median(a[:,:,3]),
                   med_max_rel=np.median(rel.max(axis=1)),
                   all_within_10pct=np.mean(rel.max(axis=1)<=.1))
        row.update({"med_rel_"+k:v for k,v in zip(NAMES,np.median(rel,axis=0))})
        rows.append(row)
    save("fit.csv",rows)
    print("Estimated both orientations with",len(rows),"case/design/noise combinations.")


if __name__ == "__main__":
    start = time.perf_counter()
    verify()
    known_pair()
    experiment()
    print("Elapsed (s):",round(time.perf_counter()-start,1))
