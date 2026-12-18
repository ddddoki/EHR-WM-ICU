"""One-hour MAP updates reconstructed by measurement and chart availability.
All relative offsets in minutes. Neither the future target metadata nor the actual next action enters the online correction."""
import os
os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',PYTHONDONTWRITEBYTECODE='1')
import io,sys,hashlib,argparse,time,csv,gzip,json,importlib.util
from collections import defaultdict
from pathlib import Path
import numpy as np
import duckdb
start=time.time()
def log(*s): print(round(time.time()-start,1),*s,file=sys.stderr,flush=True)
def digest(a):return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()
ap=argparse.ArgumentParser()
ap.add_argument('--root',type=Path,default=Path(__file__).resolve().parent.parent)
args=ap.parse_args()
B=args.root.resolve()
A=B/'csd_stage_a_20261126'
T=B/'csd_m1_two_stage_20261203'
spec=importlib.util.spec_from_file_location('prep',T/'prepare.py')
prep=importlib.util.module_from_spec(spec);spec.loader.exec_module(prep)
def registry(s):
    if s=='dev':return prep.registry()
    prior=set()
    for f in A.glob('*/PRIVATE/clock_review_samples.jsonl'):
        with f.open(encoding='utf8') as inp:
            prior.update(str(json.loads(v)['stay_id']) for v in inp if v.strip())
    with gzip.open(A/'full_v2/PRIVATE/cohort.csv.gz','rt') as f:
        return {v['stay_id']:v for v in csv.DictReader(f) if v['audit_partition']=='reserved' and not v['death_clock_uncertainty'].strip() and v['stay_id'] not in prior and min(float(v['out_hour']),float(v['death_hour'] or 'inf'))>=.5}
def run(s):
    dev=(s=='dev')
    reg=registry(s);allids=sorted(reg)
    files=sorted((T/'PRIVATE_all').glob('shard*.npz')) if dev else sorted((B/'csd_full_blueprint_20261204/PRIVATE/reserved').glob('part*.npz'))
    keys=['ep','typ','fy','act','eg'] if dev else ['sp','st','sy','sa']
    arr=[];val=[]
    for f in files:
        with np.load(f) as z:
            if keys[0] in z:arr.append([z[k] for k in keys])
            if dev:val.append(z['patient'][z['group']==1])
    p,t,y,a,*g=[np.concatenate(z) for z in zip(*arr)]
    assert (np.diff(p)>=0).all()
    if dev:
        gr=g[0];vals=np.unique(np.r_[np.concatenate(val),p[gr==1]])
        np.random.default_rng(20261204).shuffle(vals)
        fold=np.load(B/'csd_vnext_full_20261204/PRIVATE/fold.npy')
        train=(gr==0)&(t!=3)&(fold[p]!=3)
        sel=(gr==1)&(t!=3)&np.isin(p,vals[1::2])
        assert train.sum()==43433 and sel.sum()==782
        ix=np.r_[np.flatnonzero(train),np.flatnonzero(sel)]
    else:
        ix=np.arange(len(p));assert len(ix)==23060
    ids=np.unique(p[ix])
    log(s,len(ids),len(ix))
    dest=np.full(len(p),-1);dest[ix]=np.arange(len(ix))
    out={k:np.full((len(ix),*shape),np.nan,dtype=np.float32) for k,shape in
        [('actual',()),('pre_dose',()),('next_ne',()),('next_co',()),('tgt_chart',(8,)),('tgt_avail',(8,))]+
        [(v+str(tm),(2,)) for v in ('map','chart','avail') for tm in [30,60]]+
        [('a60',(2,2)),('a30',(2,2)),('known60',(2,)),('known30',(2,))]}
    con=duckdb.connect(str(A/'extracted/cohort_PRIVATE.duckdb'),read_only=True)
    con.execute('set threads=2');con.execute("set memory_limit='3GB'")
    assert con.execute("select count(*) from observations where qc='valid' and variable in ('map','hr') and (store_t is null or abs(a-greatest(t,store_t))>1e-9)").fetchone()[0]==0
    con.execute('create temp table chosen(sid varchar,b int)')
    step=800
    con.executemany('insert into chosen values (?,?)',[(allids[i],j//step) for j,i in enumerate(ids)])
    for b in range((len(ids)+step-1)//step):
        med=defaultdict(list);obs=defaultdict(list)
        for sid,*r in con.execute("""select sid,p.start,p.a,p."end",p.drug,p.rate,p.rateuom from pressors p join chosen on sid=p.stay_id where b=? and p.qc='valid' and lower(p.statusdescription)<>'bolus'""",[b]).fetchall():med[sid].append(r)
        for sid,*r in con.execute("""select sid,variable,t,a,median(value),case when source='arterial' then 2 else 1 end from observations join chosen on stay_id=sid where b=? and qc='valid' and variable in ('hr','map') group by all""",[b]).fetchall():obs[sid].append(r)
        for i in ids[step*b:step*(b+1)]:
            sid=allids[i];row=reg[sid];end=min(float(row['out_hour']),float(row['death_hour'] or 'inf'))
            times,typ,fy=prep.build(end,obs[sid],med[sid],event_index=True)
            if not dev:
                keep=typ!=3;times,typ,fy=times[keep],typ[keep],fy[keep]
            ij=slice(np.searchsorted(p,i),np.searchsorted(p,i,'right'))
            assert np.array_equal(typ,t[ij]) and np.allclose(fy,y[ij],equal_nan=True)

            rt,rv=prep.timeline(med[sid],False)
            co=np.array(sorted({w for st,aa,en,name,*_ in med[sid] if name!='norepinephrine' and en>st for w in (st,en)}))
            ne=rt[(abs(np.diff(rv[:,0]))>1.e-5)|(np.diff(rv[:,2])!=0)]
            vr=np.array(sorted((w,rank,enter,val) for k,w,enter,val,rank in obs[sid] if k=='map' and 0<=w<=enter<=end),'d').reshape(-1,4)
            keep=np.r_[np.diff(vr[:,0])!=0,True] if len(vr) else np.zeros(0,bool)
            label=vr[keep]
            for j,tm in enumerate(times):
                oi=dest[ij.start+j]
                if oi<0:continue
                kk=np.searchsorted(rt,tm,'right')
                out['pre_dose'][oi]=rv[kk-1,0]
                out['actual'][oi]=rv[kk,0]
                for key,ts in [('next_ne',ne),('next_co',co)]:
                    k=np.searchsorted(ts,tm,'right')
                    out[key][oi]=(ts[k]-tm)*60 if k<len(ts) and ts[k]<=tm+4+1.e-9 else np.inf
                good=np.isfinite(fy[j,:,1])
                if good.any():
                    jj=np.searchsorted(label[:,0],tm+prep.H[good]-1.e-9)
                    assert np.max(abs((label[jj,3]-75)/15-fy[j,good,1]))<1.e-5
                    out['tgt_chart'][oi,good]=(label[jj,0]-tm)*60
                    out['tgt_avail'][oi,good]=(label[jj,2]-tm)*60
                # For each cutoff choose from the available versions only. Never pick
                # a final revision and then mask it using its eventual store time.
                for mins in [30,60]:
                    cut=tm+mins/60
                    suffix=str(mins)
                    visible=vr[(vr[:,0]>tm+1.e-9)&(vr[:,2]<=cut+1.e-9)]
                    # Reconstruct known infusion intervals, including late backfill
                    # visible at this cutoff. Exclude all future dose changes.
                    meds=[r for r in med[sid] if r[0]<cut and r[2]>tm and r[1]<=cut+1.e-9]
                    wt,wv=prep.timeline(meds,False)
                    for h in range(mins//30):
                        left,right=tm+.5*h,tm+.5*(h+1)
                        v=visible[(visible[:,0]>left+1.e-9)&(visible[:,0]<=right+1.e-9)]
                        if len(v):
                            last=v[-1]
                            out['map'+suffix][oi,h]=(last[3]-75)/15
                            out['chart'+suffix][oi,h]=(last[0]-tm)*60
                            out['avail'+suffix][oi,h]=(last[2]-tm)*60
                        edges=np.r_[left,wt[(wt>left)&(wt<right)],right]
                        rate=wv[np.searchsorted(wt,edges[:-1],'right')]
                        avg=2*np.diff(edges) @ rate
                        out['a'+suffix][oi,h]=avg[:2]
                        out['known'+suffix][oi,h]=float(avg[2]<1.e-7)
        log(s,b)
    con.close()
    same=np.isclose(out['a60'],a[ix,:2,:2],rtol=1.e-5,atol=1.e-5).all(2)&(out['known60']==1)
    out['aligned60']=same.all(1)
    out['aligned30']=np.isclose(out['a30'][:,0],a[ix,0,:2],rtol=1.e-5,atol=1.e-5).all(1)&(out['known30'][:,0]==1)
    assert np.isfinite(out['actual']).all()
    assert np.array_equal(np.isfinite(out['tgt_chart']),np.isfinite(y[ix,:,1]))
    for h in [30,60]:
        m=out['map'+str(h)];ch=out['chart'+str(h)];av=out['avail'+str(h)]
        ok=np.isfinite(m)
        assert np.array_equal(np.isfinite(ch),ok) and np.array_equal(np.isfinite(av),ok)
        assert np.all(ch[ok]>0) and np.all(ch[ok]<=av[ok]) and np.all(av[ok]<=h+1.e-5)
    return out,p[ix],y[ix,:,1],{reg[allids[i]]['subject_id'] for i in ids}

if __name__=='__main__':
    os.umask(0o077)
    home=Path(__file__).resolve().parent
    (home/'private').mkdir(exist_ok=True)
    aa,pp,yy,g=run('dev')
    bb,qq,zz,h=run('reserved')
    assert not g.intersection(h)
    data={k:np.concatenate((aa[k],bb[k])) for k in aa}
    data['check']=digest(np.column_stack([np.r_[pp,qq],np.nan_to_num(np.r_[yy,zz])*1000]).round().astype('<i8'))
    target=home/'private/timecheck.npz'
    np.savez_compressed(target,**data)
    y=np.r_[yy,zz]
    for sl in (slice(0,43433),slice(43433,44215),slice(44215,None)):
        e=np.isfinite(y[sl,3:]).any(1)
        m=np.isfinite(data['map60'][sl]).any(1)
        a=data['aligned60'][sl]
        ne=np.minimum(data['next_ne'][sl],data['next_co'][sl])>60
        log('late, live MAP, dose matches, both, both without further actions by hour 1',
             *(int(u.sum()) for u in (e,e&m,e&a,e&m&a,e&m&a&ne)))
    log('completed',data['check'],hashlib.sha256(target.read_bytes()).hexdigest(),target.stat().st_size)
