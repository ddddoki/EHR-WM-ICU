"""Reconstruct the recorded 12-hour history at each frozen origin. Stream to a trusted sink."""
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
ap.add_argument('--root',type=Path,required=True)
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
def dose_rows(meds):
    out=[]
    for st,a,stop,name,rate,unit in meds:
        if a is None or stop<=st: continue
        enter=max(st,a)
        if name=='norepinephrine':
            ok=(unit or '').strip().lower() in ('ug/kg/min','mcg/kg/min') and rate is not None and np.isfinite(rate) and rate>=0
            out.append((st,enter,stop,10*rate if ok else 0.,0,int(not ok),1))
        else:
            out.append((st,enter,stop,0.,1,0,0))
    return np.asarray(out,'d').reshape(-1,7)
def one_drug(dr,tm):
    left=tm-12
    recent=(dr[:,1]<tm)&(dr[:,2]>=left)
    changes=defaultdict(lambda:[0.,0,0,0,0,-np.inf])
    for st,vis,en,q,oth,unk,ne in dr[recent]:
        for when,mul in [(st,1),(en,-1)]:
            if when>=tm:continue
            v=changes[when]
            v[0]+=mul*q;v[1]+=mul*oth;v[2]+=mul*unk;v[3]+=mul*ne
            v[4]+=oth;v[5]=max(v[5],vis,when)
    level=cc=uk=cnt=0
    ok=True;co_any=co_change=False;out=[]
    for when,(q,oth,unk,ne,cc_delta,known) in sorted(changes.items()):
        before=np.nan if uk>0 or cnt>1 else max(0,level)
        was=cc>0
        level+=q;cc+=oth;uk+=unk;cnt+=ne
        if when<left-1e-9:continue
        after=np.nan if uk>0 or cnt>1 else max(0,level)
        ok &= np.isfinite(before) and np.isfinite(after)
        co_any|=was or cc>0
        co_change|=cc_delta>0
        if cc_delta>0 or not np.isfinite(after-before) or abs(after-before)>1e-5:
            out.append([max(-720,(when-tm)*60),before,after,was,cc>0,cc_delta>0,max(-720,(known-tm)*60)])
    return np.array(out,'f').reshape(-1,7),[ok and uk==0 and cnt<=1,co_any or cc>0,co_change]
def run(s):
    dev=(s=='dev')
    reg=registry(s);allids=sorted(reg)
    files=sorted((T/'PRIVATE_all').glob('shard*.npz')) if dev else sorted((B/'csd_full_blueprint_20261204/PRIVATE/reserved').glob('part*.npz'))
    keys=['ep','typ','fy','eg'] if dev else ['sp','st','sy']
    arr=[];val=[]
    for f in files:
        with np.load(f) as z:
            if keys[0] in z:arr.append([z[k] for k in keys])
            if dev:val.append(z['patient'][z['group']==1])
    p,t,y,*g=[np.concatenate(z) for z in zip(*arr)]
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
    out=[None]*len(ix)
    con=duckdb.connect(str(A/'extracted/cohort_PRIVATE.duckdb'),read_only=True)
    con.execute('set threads=2');con.execute("set memory_limit='3GB'")
    con.execute('create temp table chosen(sid varchar,b int)')
    step=650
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
            dr=dose_rows(med[sid])
            vr=np.array(sorted((tm,rank,a,val) for k,tm,a,val,rank in obs[sid] if k=='map' and 0<=tm<=a<=end),'d').reshape(-1,4)
            for j,tm in enumerate(times):
                oi=dest[ij.start+j]
                if oi<0: continue
                vm=vr[(vr[:,2]<tm)&(vr[:,0]>=tm-12-1e-9)]
                if len(vm):vm=vm[np.r_[np.diff(vm[:,0])!=0,True]]
                mm=vm[:,[0,2,3,1]].copy()
                mm[:,:2]=np.maximum((mm[:,:2]-tm)*60,-720)
                dd,flags=one_drug(dr,tm)
                out[oi]=(mm.astype('f'),dd,flags)
        log(s,b)
    con.close()
    return out,p[ix],y[ix,:,1],{reg[allids[i]]['subject_id'] for i in ids}
if __name__=='__main__':
    aa,pp,yy,g=run('dev')
    bb,qq,zz,h=run('reserved')
    assert not g.intersection(h)
    log('distinct subjects',len(g),len(h))
    mt,dt,flags=zip(*(aa+bb))
    def ptr(v):return np.r_[0,np.cumsum([len(x) for x in v])].astype('i8')
    known,co,change=np.array(flags,dtype=bool).T
    check=digest(np.column_stack([np.r_[pp,qq],np.nan_to_num(np.r_[yy,zz])*1000]).round().astype('<i8'))
    total=io.BytesIO()
    np.savez_compressed(total,mp=ptr(mt),mt=np.concatenate(mt),dp=ptr(dt),dt=np.concatenate(dt),
                        ne_known=known,co_any=co,co_changed=change,check=check)
    log('Sending compressed bytes',total.tell())
    sys.stdout.buffer.write(total.getvalue())
    sys.stdout.buffer.flush()
