"""Post hoc robustness check for alternative early windows.
Re-estimate the 90th percentile drop from unpaired development controls as in measurement.py.
Use only strict dosing over 4 h, and never estimate thresholds on the reserved samples.
"""
import csv,gzip
import numpy as np
import pandas as pd
from audit_sensitivity import HERE, ARC, DATA, matched, timelines, features, med_nonempty

def main():
    raw=pd.read_pickle(ARC/"PRIVATE"/"ledger.pkl")
    dev=raw[(raw.split=="development")&(raw.real==0)].copy().reset_index(drop=True)
    ids=set(dev.stay)
    with gzip.open(DATA/"full_v2/PRIVATE/cohort.csv.gz","rt",encoding="utf8") as f:
        ends={r["stay_id"]:min(float(r["out_hour"]),float(r["death_hour"] or "inf"))
              for r in csv.DictReader(f) if r["stay_id"] in ids}
    dev["until"]=dev.stay.map(ends)
    assert dev.until.notna().all()
    reserve=matched()
    assert set(dev.p).isdisjoint(set(reserve.p))
    events=pd.concat([reserve,dev],ignore_index=True)
    drug,obs=timelines(events)
    val,rules=features(events,drug,obs)
    stable=rules[4]["strict"]
    baseline=val[:,0]; late_count=np.isfinite(val[:,5:]).sum(axis=1)
    late=med_nonempty(val[:,5:],np.nanmedian)
    dv=events.split.values=="development"
    test=~dv
    assert test.sum()==7612 and dv.sum()==27141
    report=[]
    for minutes in [30,45,60]:
        z=np.full((len(events),2),np.nan)
        for row in events.itertuples():
            i=row.Index
            if not stable[i] or not obs[i]: continue
            t,v=np.array(obs[i]).T
            idx=t.searchsorted(row.t+np.arange(3)*minutes/60)
            z[i]=[np.median(v[a:b]) if b>a else np.nan for a,b in zip(idx,idx[1:])]
        early_count=np.isfinite(z).sum(axis=1)
        early=med_nonempty(z,np.nanmin)
        drop=baseline-early
        for ne,nl in ([(2,2),(1,2),(1,1)] if minutes==30 else [(2,2)]):
            support=stable&np.isfinite(baseline)&(late_count>=nl)&(early_count>=ne)
            eligible=support&dv
            cut=max(5.,float(np.quantile(drop[eligible],.9)))
            if minutes==30 and (ne,nl)==(2,2):
                assert eligible.sum()==193 and cut==14.
            score=support&(drop>=cut)
            half=score&(late-early>=drop/2)
            both=score[:3806]&score[3806:7612]
            red=test&(events.real.values==1); ctrl=test&(events.real.values==0)
            report.append(dict(early_bin_minutes=minutes,min_early=ne,min_late=nl,
                               development_n=int(eligible.sum()),development_p90=cut,
                               reduction_scorable=int((red&score).sum()),control_scorable=int((ctrl&score).sum()),
                               reduction_half=int((red&half).sum()),control_half=int((ctrl&half).sum()),
                               both_scorable=int(both.sum())))
    df=pd.DataFrame(report)
    print(df.to_string(index=False))
    df.to_csv(HERE/"recalibrated.csv",index=False)

if __name__=="__main__": main()
