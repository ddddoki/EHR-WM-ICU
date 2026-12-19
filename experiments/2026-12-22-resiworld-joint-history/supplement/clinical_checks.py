"""Re-score the 2 x 2 feature ablation with a fixed response readout.

Run locally with authorized frozen arrays. No fitting or event-level export.
Paired gains are reference minus candidate, in mmHg. The interaction is the
increment for historical fits with per-agent features minus that without.
"""
from pathlib import Path
import csv
import numpy as np
HERE=Path(__file__).resolve().parent
import sys
ROOT=Path(sys.argv[1])
PRIOR=ROOT/'resiworld_persistence_p0_20261221'/'private'
JOINT=ROOT/'resiworld_joint_history_20261222'
def scores():
    rows=[]
    with (JOINT/'results/clinical_mae.csv').open(encoding='utf-8-sig') as f:
        ref={(r['site'],r['task'],r['model']):float(r['mae']) for r in csv.DictReader(f) if r['group']=='all'}
    keys=('rw','record','C','D','H','J')
    data=[]
    for seed in (1203,1204,1205):
        with np.load(JOINT/'private'/f'out_{seed}.npz') as d:
            data.append({k:d[k] for k in keys})
    for site,sl,n in [('reserved',slice(0,8956),8956),('eicu',slice(8956,None),6741)]:
        with np.load(PRIOR/f'{site}.npz') as z:
            mask=z['mask']
            pid,cluster,y=(z[k][mask] for k in ('pid','cluster','y'))
        assert len(pid)==n
        ids,index,count=np.unique(pid,return_inverse=True,return_counts=True)
        w=1/count[index]
        _,ci=np.unique(cluster,return_inverse=True)
        K=int(ci.max())+1
        assert (len(ids),K)==((1445,1445) if site=='reserved' else (698,49))
        v={k:np.mean([d[k][sl] for d in data],axis=0) for k in keys}
        for mode in ('hold','record'):
            q={k:(v[k] if mode=='hold' else v[k]+v['record']-v['rw']) for k in ('C','D','H','J','rw')}
            err={k:np.nanmean(np.abs(a-y*15),axis=1) for k,a in q.items()}
            assert all(np.isfinite(e).all() for e in err.values())
            mean={k:np.average(e,weights=w) for k,e in err.items()}
            for k in (['C','D','H','J','rw'] if mode=='hold' else ['C','H','rw']):
                refkey=k+'_orig_delta' if mode=='record' and k!='rw' else k
                assert abs(mean[k]-ref[site,mode,refkey])<1e-5
            diff={b+'-'+a:err[b]-err[a] for b,a in [('C','H'),('D','J'),('C','D'),('H','J'),('rw','H')]}
            diff['interaction']=diff['D-J']-diff['C-H']
            stats=np.stack([np.bincount(ci,weights=w*e) for e in diff.values()],1)
            den=np.bincount(ci,weights=w)
            rng=np.random.default_rng(3366)
            boot=[]
            for j in range(10):
                b=rng.multinomial(K,np.full(K,1/K),size=500).astype(float)
                boot.append((b@stats)/(b@den)[:,None])
            lo,hi=np.quantile(np.vstack(boot),[.025,.975],axis=0)
            for i,(k,e) in enumerate(diff.items()):
                rows.append(dict(site=site,task=mode,events=n,patients=len(ids),clusters=K,
                    **mean,comparison=k,gain=np.average(e,weights=w),lo=lo[i],hi=hi[i]))
            print(site,mode,' '.join(k+' %.5f'%val for k,val in mean.items()))
            print('Change with drugs included and interaction',[(r['comparison'],*[round(r[k],5) for k in ('gain','lo','hi')]) for r in rows[-6:] if r['comparison'] in ('D-J','interaction','H-J')])
    return rows

HOURS = (2, 2.5, 3, 3.5, 4)
PANELS = (
    ("fall", "(a) Fall ≥10"),
    ("small", "(b) Absolute change <10"),
    ("rise", "(c) Rise ≥10"),
)
MODELS = {"base": "rw", "final": "H", "routine": "C", "gru": "gru", "ehr_wm": "ehr"}


def snapshot(root):
    """Recover and check the same maintenance forecasts as clinical_score.py."""
    joint = root / "resiworld_joint_history_20261222"
    prior = root / "resiworld_persistence_p0_20261221" / "private"
    with np.load(prior / "eicu.npz", allow_pickle=False) as cohort:
        mask = cohort["mask"]
        person, site, early, target = (cohort[k][mask] for k in ("pid", "cluster", "maps", "y"))
    if (len(person), len(np.unique(person)), len(np.unique(site))) != (6741, 698, 49):
        raise ValueError("Unexpected eICU cohort")

    # MIMIC-IV precedes eICU in the frozen three-seed files. The H readout
    # equals the final forecast when the specified input is maintenance.
    seeds = []
    for seed in (1203, 1204, 1205):
        with np.load(joint / "private" / f"out_{seed}.npz", allow_pickle=False) as out:
            seeds.append({k: out[k][8956:] for k in ("rw", "H", "C")})
    pred = {k: np.mean([s[k] for s in seeds], axis=0) for k in seeds[0]}
    with np.load(prior / "eicu_hold_old.npz", allow_pickle=False) as old:
        test = old["part"] == 2
        np.testing.assert_allclose(pred["rw"], 15 * old["rw"][test][mask], atol=.001, rtol=0)
        for k in ("gru", "ehr"):
            pred[k] = 15 * old[k][test][mask]

    with (joint / "results" / "clinical_mae.csv").open(encoding="utf-8-sig", newline="") as src:
        reference = {r["model"]: float(r["mae"]) for r in csv.DictReader(src)
                     if (r["site"], r["group"], r["task"]) == ("eicu", "all", "hold")}
    _, index, counts = np.unique(person, return_inverse=True, return_counts=True)
    for k, forecast in pred.items():
        err = np.nanmean(np.abs(forecast - 15 * target), axis=1)
        score = np.average(err, weights=1 / counts[index])
        if not np.isfinite(forecast).all() or abs(score - reference[k]) > 1e-6:
            raise ValueError(f"Full-cohort maintenance mismatch for {k}")
    preds = {label: 75 + pred[k].astype(float) for label, k in MODELS.items()}
    return person, site, 75 + 15 * early.astype(float), 75 + 15 * target.astype(float), preds


def paired_intervals(errors, cluster, weights):
    """Resample hospitals jointly for the four contrasts, as in clinical_score.py."""
    den = np.bincount(cluster, weights=weights)
    n = len(den)
    mult = np.random.default_rng(3366).multinomial(n, np.full(n, 1 / n), size=5000)
    mass = mult @ den
    intervals = {}
    for key, loss in errors.items():
        if key == "final":
            continue
        delta = (loss - errors["final"]).mean(axis=1)
        num = np.bincount(cluster, weights=weights * delta)
        lo, hi = np.quantile((mult @ num) / mass, [.025, .975])
        intervals[key + "_minus_final_lo95"] = lo
        intervals[key + "_minus_final_hi95"] = hi
    return intervals


def summarize(root):
    person, site, early, target, predictions = snapshot(root)
    full = np.isfinite(early).all(axis=1) & np.isfinite(target).all(axis=1)
    if (full.sum(), len(np.unique(person[full]))) != (6434, 684):
        raise ValueError("Complete-window denominator changed")
    # Remove float32 standardization noise at the two inclusive boundaries.
    change = np.round(early[:, 1] - early[:, 0], 4)
    strata = (change <= -10, np.abs(change) < 10, change >= 10)
    rows = []
    for (group, _), subset in zip(PANELS, strata):
        use = full & subset
        people, index, counts = np.unique(person[use], return_inverse=True, return_counts=True)
        weights = 1 / counts[index]
        sites, cluster = np.unique(site[use], return_inverse=True)
        if len(people) < 100:
            raise ValueError("Unexpectedly small stratum")

        def mean(a):
            return np.average(a, axis=0, weights=weights)

        y = target[use]
        first, second = mean(early[use])
        errors = {k: np.abs(v[use] - y) for k, v in predictions.items()}
        intervals = paired_intervals(errors, cluster, weights)
        series = {"observed_mean": mean(y)}
        for k, v in predictions.items():
            series[k + "_mean"] = mean(v[use])
            series[k + "_mae"] = mean(errors[k])
            if k != "final":
                series[k + "_minus_final_mae"] = mean(errors[k] - errors["final"])
        stats = dict(cohort="eICU", schedule="maintenance", group=group, events=int(use.sum()),
                     patients=len(people), hospitals=len(sites), prefix_0_30=first, prefix_30_60=second)
        for j, hour in enumerate((*HOURS, "pooled")):
            values = {k: float(a.mean() if hour == "pooled" else a[j]) for k, a in series.items()}
            ci = intervals if hour == "pooled" else dict.fromkeys(intervals, "")
            rows.append(dict(**stats, hour=hour, **values, **ci))
    if sum(row["events"] for row in rows if row["hour"] == "pooled") != full.sum():
        raise ValueError("Incomplete partition")
    return rows



def save(name,rows):
    with (HERE/name).open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n')
        w.writeheader()
        w.writerows(rows)
if __name__=='__main__':
    save('factorial.csv',scores())
    save('case_profiles_summary.csv',summarize(ROOT))
