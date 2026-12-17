"""Post hoc diagnostic. Distinguish a single observed clock from two clocks in one bin.
Keep the same matches, 4-h strict dosing, 2-4-h late observations and 14 mmHg threshold.
Requires the original restricted MIMIC files. Only writes aggregate counts.
"""
import numpy as np
import pandas as pd
from audit_sensitivity import HERE, matched, timelines, features, med_nonempty

def main():
    events=matched()
    drug,obs=timelines(events)
    val,rules=features(events,drug,obs)
    supported=rules[4]["strict"]
    baseline=np.isfinite(val[:,0])
    late=(np.isfinite(val[:,5:]).sum(axis=1)>=2)
    b=val[:,0]
    early_count=np.zeros(len(events),int)
    for row in events.itertuples():
        early_count[row.Index]=sum(row.t<=ts<row.t+1 for ts,v in obs[row.Index])
    diag=[]
    bins=[]
    for arm,flag in [("reduction",1),("control",0)]:
        q=(events.real.values==flag)&supported&baseline
        e=np.isfinite(val[:,1:3]).sum(axis=1)
        parts=[(early_count==0),(early_count==1),(early_count>=2)&(e==1),(e==2)]
        count=[int((x&q).sum()) for x in parts]
        assert sum(count)==int(q.sum())
        diag.append(dict(arm=arm,strict_with_baseline=int(q.sum()),zero_times=count[0],one_time=count[1],
                         multiple_same_bin=count[2],multiple_both_bins=count[3],
                         two_times_also_late=int((q&late&(early_count>=2)).sum())))
    for minutes in [30,45,60]:
        z=np.full((len(events),2),np.nan)
        for row in events.itertuples():
            i=row.Index
            if not supported[i] or not obs[i]: continue
            t,v=np.array(obs[i]).T
            idx=t.searchsorted(row.t+np.arange(3)*minutes/60)
            z[i]=[np.median(v[a:b]) if b>a else np.nan for a,b in zip(idx,idx[1:])]
        ok=supported&baseline&late&np.isfinite(z).all(axis=1)
        score=ok&(b-np.min(z,axis=1)>=14)
        both=score[:3806]&score[3806:]
        for arm,flag in [("reduction",1),("control",0)]:
            m=events.real.values==flag
            bins.append(dict(arm=arm,origins=int(m.sum()),early_bin_minutes=minutes,end_early_minutes=minutes*2,
                             supported=int((m&ok).sum()),scorable=int((m&score).sum()),both_scorable=int(both.sum()),
                             scorable_patients=events.loc[m&score,"p"].nunique()))
    a=pd.DataFrame(diag)
    bdf=pd.DataFrame(bins)
    assert bdf.iloc[0].supported==17 and bdf.iloc[0].scorable==2
    print(a.to_string(index=False))
    print(bdf.to_string(index=False))
    a.to_csv(HERE/"early_times.csv",index=False)
    bdf.to_csv(HERE/"early_window.csv",index=False)

if __name__=="__main__": main()
