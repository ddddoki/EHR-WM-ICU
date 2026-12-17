"""Recompute P0-4 from the event clock and the original MIMIC-IV ledger.
Run locally via python -B audit_sensitivity.py. Outputs contain only aggregates.
"""
from pathlib import Path
from collections import defaultdict, Counter
import csv, json, ast, gzip, hashlib, sys, itertools
import numpy as np
import pandas as pd
import duckdb
from scipy.spatial import cKDTree
import scipy

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
ARC = ROOT / "circuvista_abstract_20261207"
DATA = ROOT / "csd_stage_a_20261126"
PREP = ROOT / "csd_m1_gru96_four_groups_20261203" / "prepare.py"
EPS = 1e-5

def import_defs(path, names):
    # Do not run archived setup code (it creates directories). Use the original pure functions.
    tree = ast.parse(path.read_text(encoding="utf-8-sig"))
    tree.body = [n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in names]
    assert {n.name for n in tree.body} == set(names)
    scope = dict(np=np, pd=pd, cKDTree=cKDTree, defaultdict=defaultdict)
    exec(compile(tree,str(path),"exec"),scope)
    return scope

def matched():
    mm = import_defs(ARC/"measurement.py",["matches","vec"])
    src = pd.read_pickle(ARC/"PRIVATE"/"ledger.pkl")
    sample = src[src.split=="reserved"]
    pairs=mm["matches"](sample)
    assert pairs.shape == (3806,2)
    assert len(np.unique(pairs.ravel())) == pairs.size
    events=sample.loc[pairs.T.ravel()].reset_index(drop=True)
    assert (events.real.to_numpy()==np.repeat([1,0],3806)).all()
    assert (events.p.values[:3806]==events.p.values[3806:]).sum()==1541
    ends={}
    ids=set(events.stay)
    with gzip.open(DATA/"full_v2/PRIVATE/cohort.csv.gz","rt",encoding="utf8") as f:
        for row in csv.DictReader(f):
            if row["stay_id"] in ids:
                ends[row["stay_id"]]=min(float(row["out_hour"]),float(row["death_hour"] or "inf"))
    events["until"]=events.stay.map(ends)
    assert events.until.notna().all()
    return events

def timelines(events):
    # Read only records needed by the selected origins. Match ledger.py grouping by t, a and source rank.
    with duckdb.connect(str(DATA/"extracted/cohort_PRIVATE.duckdb"),read_only=True,
                        config={"threads":"2","memory_limit":"1GB","temp_directory":str(HERE/"scratch")}) as db:
        selected=events[["stay","t","until"]].reset_index().rename(columns={"index":"rownum","t":"origin"})
        db.register("selected",selected)
        meds=defaultdict(list)
        for stay,*med in db.execute("""
          SELECT stay_id,start,a,"end",drug,rate,rateuom FROM pressors
          WHERE qc='valid' AND lower(statusdescription)<>'bolus'
          AND stay_id IN (SELECT stay FROM selected)
        """).fetchall():
            meds[stay].append(med)
        print("Reconstructing original infusion timelines",flush=True)
        timeline=import_defs(PREP,["timeline"])["timeline"]
        drug={k:timeline(m,False) for k,m in meds.items()}
        print("Reconstructing arterial-first MAP on the observation clock",flush=True)
        rows=db.execute("""
          WITH src AS (
            SELECT s.rownum AS ix, o.t, o.a, median(o.value) AS val,
                   CASE WHEN o.source='arterial' THEN 2 ELSE 1 END AS priority
            FROM observations o JOIN selected s ON o.stay_id=s.stay
            WHERE o.qc='valid' AND o.variable='map'
                AND 0<=o.t AND o.t<=o.a AND o.a<=s.until
                AND o.t>=s.origin-1 AND o.t<s.origin+4 GROUP BY ALL
          ), best AS (SELECT *,max(priority) OVER (PARTITION BY ix,t) AS top_rank FROM src)
          SELECT ix,t,median(val) AS v FROM best WHERE priority=top_rank GROUP BY ix,t ORDER BY ix,t
        """).fetchall()
        obs=defaultdict(list)
        for i,t,v in rows: obs[i].append((t,v))
    return drug,obs

def features(events,drug,obs):
    n=len(events)
    val=np.full((n,9),np.nan)
    criteria=["strict","within10","within20","no_higher","ignore_dose"]
    rules={h:{q:np.zeros(n,bool) for q in criteria} for h in [2,3,4]}
    first=[]
    for r in events.itertuples():
        i=r.Index
        if obs[i]:
            t,v=np.array(obs[i]).T
            cut=t.searchsorted(r.t+np.r_[-1,np.arange(9)/2])
            val[i]=[np.median(v[a:b]) if b>a else np.nan for a,b in zip(cut,cut[1:])]
        rt,rv=drug[r.stay]
        k=rt.searchsorted(r.t,"right")
        assert abs(rv[k,0]-r.new)<=EPS and not rv[k,1:].any()
        pos=np.flatnonzero((np.abs(np.diff(rv[k:],axis=0))>EPS).any(1))
        idx=k+pos[0] if len(pos) else len(rt)
        stop=rt[idx] if idx<len(rt) else np.inf
        label="observed"
        if r.until < r.t+4 and r.until<=stop: label="exit"
        elif stop<r.t+4:
            after=rv[idx+1]
            label="unknown" if after[2] else ("escalation" if after[1] or after[0]>r.new+EPS else "other_change")
        elif not (np.isfinite(val[i,:3]).all() and np.isfinite(val[i,5:]).sum()>=2): label="insufficient"
        first.append(label)
        for h in rules:
            if r.until < r.t+h: continue
            window=rv[k:rt.searchsorted(r.t+h,"left")+1]
            known=not window[:,1:].any()
            a=window[:,0]
            strict=stop>=r.t+h
            rules[h]["strict"][i]=strict
            rules[h]["ignore_dose"][i]=True
            if not known: continue
            assert not strict or np.max(abs(a-r.new))<=EPS
            for tol in [10,20]:
                rules[h][f"within{tol}"][i]=(np.max(abs(a-r.new))<=tol*r.new/100+EPS and
                                                (not r.real or np.max(a)<r.start-EPS))
            rules[h]["no_higher"][i]=np.max(a)<=r.new+EPS
    assert (events.status==np.array(first)).all(), Counter(zip(events.status,first))
    for h in rules:
        q=rules[h]
        assert (q["strict"]<=q["within10"]).all() and (q["within10"]<=q["within20"]).all()
        assert (q["strict"]<=q["no_higher"]).all()
    return val,rules

def med_nonempty(x,fn):
    use=np.isfinite(x).any(axis=1)
    y=np.full(len(x),np.nan)
    y[use]=fn(x[use],axis=1)
    return y

def stats(events,val,rules):
    b=val[:,0]
    e=med_nonempty(val[:,1:3],np.nanmin)
    early=np.isfinite(val[:,1:3]).sum(axis=1)
    data=[]; stages=[]; samples=[]; summaries=[]
    masks=[(arm,events.real.to_numpy()==kind) for arm,kind in [('reduction',1),('control',0)]]
    p=events.p.to_numpy()
    clusters={arm:np.unique(p[m],return_inverse=True)[1] for arm,m in masks}
    rng=np.random.default_rng(193780)
    bs={arm:rng.integers(0,c.max()+1,(2000,c.max()+1),dtype=np.int32) for arm,c in clusters.items()}
    for start,h in [(2,4),(1,2),(1,3),(2,3),(1,4)]:
        v=val[:,1+start*2:1+h*2]
        late=np.isfinite(v).sum(axis=1)
        l=med_nonempty(v,np.nanmedian)
        modes=[(2,2),(2,1),(1,2),(1,1)]
        if v.shape[1]>2: modes.append((2,v.shape[1]))
        for (ne,nl),(policy,ok) in itertools.product(modes,rules[h].items()):
            map_ok=np.isfinite(b)&(early>=ne)&(late>=nl)
            supported=map_ok&ok
            design=dict(late_start_h=start,followup_h=h,min_early=ne,min_late=nl,dose=policy)
            main= (start,h,ne,nl,policy)==(2,4,2,2,'strict')
            if main:
                assert (supported==(events.status.values=='observed')).all()
                np.testing.assert_allclose(np.c_[b,e,l][supported],events.loc[supported,["B","E","L"]].values)
            for arm,m in masks:
                stage=dict(**design,arm=arm,origins=int(m.sum()),patients=len(np.unique(p[m])),
                           complete_icu=int((m&rules[h]["ignore_dose"]).sum()),dose_pass=int((m&ok).sum()),
                           baseline_on_dose=int((m&ok&np.isfinite(b)).sum()),
                           baseline_early_on_dose=int((m&ok&np.isfinite(b)&(early>=ne)).sum()),
                           supported=int((m&supported).sum()),map_pass_any_dose=int((m&map_ok&rules[h]["ignore_dose"]).sum()),
                           supported_patients=len(np.unique(p[m&supported])))
                stages.append(stage)
                for drop in [14,10,5]:
                    score=supported&(b-e>=drop)
                    rebound=score&(l-e>=(b-e)*0.5)
                    out=dict(**stage,cutoff=drop,scorable=int((m&score).sum()),scorable_pct=100*float(score[m].mean()),
                             scorable_patients=len(np.unique(p[m&score])),half_recovery=int((m&rebound).sum()),
                             both_supported=int((supported[:3806]&supported[3806:]).sum()),
                             both_scorable=int((score[:3806]&score[3806:]).sum()))
                    data.append(out)
                    if main and drop==14:
                        old=json.loads((ARC/"measurement.json").read_text())["reserved"]["true_matched" if arm=="reduction" else "pseudo_matched"]
                        for key,ref in [('patients','patients'),('supported','observable'),('scorable','discernible'),('scorable_patients','score_patients'),('half_recovery','recovered')]:
                            assert out[key]==old[ref]
                        assert out["both_supported"]==1 and out["both_scorable"]==0
                    select=main or (drop==14 and (
                        (start,h)==(2,4) and ((policy=='strict' or (ne,nl) in [(1,1),(2,2)]))
                        or (start,h) in [(1,2),(1,3),(2,3),(1,4)] and policy=='strict' and (ne,nl) in [(1,1),(2,2)]))
                    if select:
                        idx=clusters[arm]
                        rep=bs[arm]
                        num=np.bincount(idx,weights=score[m])[rep].sum(1)
                        den=np.bincount(idx)[rep].sum(1)
                        low,high=100*np.quantile(num/den,[.025,.975])
                        samples.append({**out,"low_pct":low,"high_pct":high})
    for name,records in [('grid',data),('stages',stages),('selected',samples)]:
        pd.DataFrame(records).to_csv(HERE/(name+'.csv'),index=False,float_format='%.6f')
    frame=pd.DataFrame(data)
    print("Verified 7,612 original status labels and exact B,E,L values for the 40 supported events",flush=True)
    print(pd.DataFrame(samples).query("arm=='reduction'")[["late_start_h","followup_h","min_early","min_late","dose","cutoff","dose_pass","supported","scorable","scorable_patients","half_recovery","both_scorable"]].to_string(index=False))
    return len(frame)//6

if __name__=="__main__":
    df=matched()
    print("Matched 3,806 pairs",flush=True)
    drug,obs=timelines(df)
    val,rules=features(df,drug,obs)
    ngrid=stats(df,val,rules)
    files=[ARC/"measurement.py",PREP,ARC/"measurement.json",HERE/"PROTOCOL.md",Path(__file__)]
    checks=dict(pairs=3806,patients_reduction=1126,patients_control=1034,exact_status_matches=7612,
                verified_raw_triplets=40,drop_thresholds=[14,10,5],designs_at_one_cutoff=ngrid,
                cluster_draws=2000,seed=193780,versions=dict(python=sys.version.split()[0],duckdb=duckdb.__version__,pandas=pd.__version__,numpy=np.__version__,scipy=scipy.__version__),
                sha256={path.name:hashlib.sha256(path.read_bytes()).hexdigest() for path in files})
    (HERE/"checks.json").write_text(json.dumps(checks,indent=2),encoding="utf8")
