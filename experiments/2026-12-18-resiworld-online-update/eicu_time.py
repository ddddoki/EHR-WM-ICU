"""eICU observation-time approximation. No independent entry time available.
Keep all source joins and grouping within DuckDB. Never fetch an identifier.
Recheck every event using the full treatment, outcomes and 19 history fields.
"""
import os, sys, hashlib
from pathlib import Path
os.umask(0o077)
sys.dont_write_bytecode = True
os.environ.update(OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1')
import numpy as np
H=Path(__file__).resolve().parent
P=H/'private'
P.mkdir(exist_ok=True)
OLD=H.parent/'resiworld_review6_20261217/eicu'
sys.path.insert(0,str(OLD))
import cohort
from hist_build import build,timeline

def stream(db):
    # No hospital, admission or person keys leave the read-only database.
    # Interleave an anonymous end marker after each observation/dose stream.
    rows=db.execute("""with series as (
        select sid,0 as stage,t,hr_value hr,map_value mp,NULL::varchar drug,
               NULL::double dose,NULL::double finish
        from observations join chosen on sid=stay_id where t>=0 and t<=cutoff
        union all
        select sid,1,t,NULL,NULL,family,rate,least(until_t,cutoff)
        from spans join chosen using(sid)
        where t<cutoff and rate>0 and until_t-t<=360
        union all
        select sid,2,cutoff,NULL,NULL,NULL,NULL,NULL from chosen
    ) select stage,t,hr,mp,drug,dose,finish from series order by sid,stage,t""")
    obs,med=[],[]
    for chunk in iter(lambda: rows.fetchmany(65536),[]):
        for stage,t,hr,mp,name,dose,finish in chunk:
            if stage==0:
                for key,v in [('hr',hr),('map',mp)]:
                    if v is not None and np.isfinite(v):
                        obs.append((key,t/60,t/60,v,2))
            elif stage==1:
                med.append((t/60,t/60,finish/60,name,dose,
                            'mcg/kg/min' if name==cohort.DRUGS[0] else 'other'))
            else:
                if med:yield t,obs,med
                obs,med=[],[]
    assert not obs and not med

def main():
    with np.load(OLD/'PRIVATE/external.npz') as z:
        d={k:z[k] for k in ('st','sa','sx','sy')}
    cwd=Path.cwd()
    try:
        os.chdir(OLD)
        db=cohort.setup()
    finally:
        os.chdir(cwd)
    print('Read-only session ready',flush=True)
    cols=[*range(6),*range(9,21),33]
    N=len(d['st']);assert N==6877
    out={k:np.full((N,2),np.nan,dtype='f') for k in ('map30','map60','chart30','chart60')}
    out['next_ne']=np.full(N,np.inf,dtype='f')
    out['next_co']=np.full(N,np.inf,dtype='f')
    out['tgt_chart']=np.full((N,8),np.nan,dtype='f')
    k=0;groups=0
    for cutoff,obs,med in stream(db):
        _,_,_,x,a,y,typ,h=build(cutoff/60,obs,med,return_origins=True)
        good=(typ<3)&(h*60+255<cutoff-1.e-6)&np.isfinite(y[:,3:,1]).any(1)
        m=int(good.sum())
        if not m:continue
        sl=slice(k,k+m)
        assert np.array_equal(typ[good],d['st'][sl])
        assert np.array_equal(y[good],d['sy'][sl],equal_nan=True)
        assert np.allclose(a[good],d['sa'][sl],atol=1.e-6)
        assert np.allclose(x[good][:,:,cols],d['sx'][sl][:,:,cols],atol=1.e-6)
        rt,rv=timeline(med,False)
        ne=rt[abs(np.diff(rv[:,0]))>1.e-5]
        co=np.array(sorted({q for st,_,en,name,_,_ in med if name!=cohort.DRUGS[0] for q in (st,en)}))
        ot,ov=np.array([(tm,v) for key,tm,_,v,_ in obs if key=='map']).T
        for j,t in enumerate(h[good],k):
            for key,ts in [('next_ne',ne),('next_co',co)]:
                pos=np.searchsorted(ts,t,'right')
                if pos<len(ts) and ts[pos]-t<=4.+1.e-9:
                    out[key][j]=(ts[pos]-t)*60
            has=np.isfinite(d['sy'][j,:,1])
            ix=np.searchsorted(ot,t+(np.flatnonzero(has)+1)*.5-1.e-9)
            assert np.allclose((ov[ix]-75)/15,d['sy'][j,has,1],atol=1.e-5)
            out['tgt_chart'][j,has]=(ot[ix]-t)*60
            for w in range(2):
                l=t+.5*w;r=l+.5
                pos=np.searchsorted(ot,r+1.e-9,'right')-1
                if pos<0 or ot[pos]<=l+1.e-9:continue
                out['map60'][j,w]=(ov[pos]-75)/15
                out['chart60'][j,w]=(ot[pos]-t)*60
        groups+=1;k+=m
        if groups%250==0:print('Aligned groups and events',groups,k,flush=True)
    db.close()
    assert k==N and groups==709
    out['map30'][:,0]=out['map60'][:,0]
    out['chart30'][:,0]=out['chart60'][:,0]
    for h in (30,60):
        chart=out['chart'+str(h)];m=np.isfinite(chart)
        assert np.array_equal(m,np.isfinite(out['map'+str(h)]))
        assert (chart[m]>0).all() and (chart[m]<=h).all()
    f=P/'eicu_time.npz'
    np.savez_compressed(f,**out)
    m=np.isfinite(out['map60'])
    print('Events, any, both, 30 only, 60 only',N,m.any(1).sum(),m.all(1).sum(),(m[:,0]&~m[:,1]).sum(),(m[:,1]&~m[:,0]).sum())
    print('SHA256',hashlib.sha256(f.read_bytes()).hexdigest())
if __name__=='__main__':main()
