"""Patient-paired MIMIC scoring of the frozen approaches and three clinical routers.

Run on the authorized clinical host. Writes aggregate rows only. Conditional
on the three fitted seeds, every group uses shared draws for every contrast.
"""
from pathlib import Path
import csv
import importlib.util
import json
import os
import sys

os.umask(0o077)
sys.dont_write_bytecode = True
for name in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS'):
    os.environ[name] = '1'
os.environ['CUDA_VISIBLE_DEVICES'] = ''
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = Path(os.environ.get('RESIWORLD_ROOT', HERE.parent))
EVENTS = ROOT / 'resiworld_paths_20261218' / 'clinical' / 'private'
EVIDENCE = ROOT / 'resiworld_evidence_20261218'
SEEDS = (1203, 1204, 1205)
BOOT = 5000
RNG = 20261218
TOL = 5.e-5
EPS = 1.e-4  # mmHg, above float32 numerical dust
N = 23060
ARMS = ('full', 'single', 'no_score', 'joint')


def find(env, pattern, file=None):
    if os.environ.get(env):
        return Path(os.environ[env])
    paths = [p for p in sorted(ROOT.glob(pattern)) if file is None or (p/file).is_file()]
    if len(paths) != 1:
        raise RuntimeError(f'Found {len(paths)} candidates. Supply {env} explicitly.')
    return paths[0]


def save(path, rows):
    with path.open('w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def assert_close(a, b, tol=TOL):
    # Avoid including individual values in error messages.
    if np.shape(a) != np.shape(b) or not np.allclose(a,b,atol=tol,rtol=0,equal_nan=True):
        raise ValueError('Archived panel or prediction mismatch')


def load_panels(meta):
    registry = find('REGISTRY', 'csd_resilience_20261207*/registry.json')
    if registry.is_dir():
        registry = registry/'registry.json'
    overlap = int(json.loads(registry.read_text())['registry_development_reserved_subject_overlap'])
    assert overlap == 0
    with np.load(EVENTS/'events.npz') as z:
        part, pid, y = z['part'], z['pid'], z['y']
        hold = part == 2
        x = z['x'][hold]
    assert np.bincount(part).tolist() == [43433,782,N]
    assert not np.intersect1d(pid[part==0],pid[part==1]).size
    # Development and reserved groups have separate ID dictionaries.
    train = (part==0) & np.isfinite(y[:,3:]).any(1)
    select = (part==1) & np.isfinite(y[:,3:]).any(1)
    assert train.sum()==42898 and select.sum()==767
    p, y = pid[hold], y[hold].astype('d')
    obs = np.isfinite(y) & (x[:,-1:,8]==0)
    late = obs.copy()
    late[:,:3] = False
    ok = late.any(1)
    frozen = find('FROZEN', 'resiworld_replay_clinical_20261218*/PRIVATE', 'sample.npz')
    with np.load(frozen/'sample.npz') as z:
        assert np.array_equal(z['p'],p) and np.array_equal(z['sel'],ok)
        assert_close(y,z['y'],0.)
        assert_close(x[:,-1,1],z['dose'],0.)
        typ = z['typ']
    with np.load(EVIDENCE/'private'/'evidence.npz') as z:
        hist, sigma, ll = z['n']>0, z['sigma'], z['full'][hold]
    assert np.isfinite(sigma).all() and np.isfinite(ll).all()
    cut = float(np.median(sigma[train & hist]))
    has = hist[hold]
    groups = {'all':ok,'reduced':typ==1,'stopped':typ==2,'increased':typ==0,
              'history':has,'none':~has,'history_low':has & (sigma[hold]<=cut),
              'history_high':has & (sigma[hold]>cut)}
    masks = {g:late & keep[:,None] for g,keep in groups.items()}
    for g, count in dict(all=22789,reduced=11282,stopped=2000,increased=9507,
                         history=16965,none=5824).items():
        assert masks[g].any(1).sum() == count
    assert late.sum()==66671 and np.unique(p[ok]).size==1707
    with np.load(ROOT/'resiworld_p0_feedback_20261216'/'pred_reserved.npz') as z:
        assert np.array_equal(z['p'],p)
        assert_close(z['y'],y*15+75,1.e-4)
        raw, info = z['raw'], z['info']
        assert_close(raw[:,[1,9,10,11,12,17,18,19,33]],x[:,-1],1.e-5)
        assert np.array_equal(info[:,6:]<999,np.isfinite(y))
        original_new = z['indexmu'].astype('d')
    before = info[:,6:] < np.minimum(info[:,3:4],info[:,4:5])-1.e-6
    aligned = ((raw[:,33]==0) & (abs(info[:,0]-raw[:,9])<1.e-5)
               & (raw[:,17]>0) & (raw[:,18]<2/24))
    strict = obs & before & aligned[:,None]
    with np.load(ROOT/'resiworld_gain_20261217'/'meta_reserved.npz') as z:
        assert np.array_equal(z['p'],p) and np.array_equal(z['obs'],obs)
        assert np.array_equal(z['align'],aligned) and np.array_equal(z['stable'],strict)
        assert_close(z['y'],y*15+75,1.e-4)
    strict[:,2:] = False
    assert (strict.sum(),strict.any(1).sum(),len(np.unique(p[strict.any(1)])))==(7101,6679,1420)
    masks['early'] = strict
    new = np.repeat(x[:,-1:,1:3],8,axis=1)
    new[:,:,0] = info[:,1:2]  # actual index rate, not the rate 30 minutes later
    meta.update(registry_overlap=overlap,partition_labels_local=True,
                part_counts=np.bincount(part).tolist(),train_late=int(train.sum()),select_late=int(select.sum()),
                sigma_cut_train_history_median=cut,sigma_low_rule='<=',sigma_train_n=int((train & hist).sum()),
                alignment='Verified p, outcome matrix, final history vector, masks and observed doses')
    return frozen, hold, p, x, y, new, ll, masks, original_new


def load_head_module():
    # Isolate the archived clinical CPU head from other train.py files.
    import torch
    torch.set_num_threads(1)
    sys.path.insert(0,str(EVIDENCE))
    spec=importlib.util.spec_from_file_location('mimic_evidence_train',EVIDENCE/'train.py')
    mod=importlib.util.module_from_spec(spec)
    sys.argv.append('--cpu')
    try:
        spec.loader.exec_module(mod)
    finally:
        sys.argv.pop()
        sys.path.pop(0)
    torch.set_num_threads(1)
    return mod


def new_baselines(mod, seed, x, new, ll, hold, gain):
    import torch
    models={}
    for kind in ('full','fixed'):
        state=torch.load(EVIDENCE/'private'/f'head{seed}_{kind}.pt',map_location='cpu',weights_only=True)
        m=mod.Head(len(state['loc'])).eval()
        m.load_state_dict(state['params'])
        models[kind]=(m,state['loc'],state['scale'])
    with np.load(EVENTS/f'cache{seed}.npz') as z:
        states=z['p'][hold]
    out={k:[] for k in ('full','fixed','prior')}
    with torch.inference_mode():
        for sl in mod.slices(len(x),1024):
            xx,pp=mod.T(x[sl]),mod.T(states[sl])
            d=mod.make(xx,mod.T(new[sl]),pp)
            u=xx[:,-1,1:2].clamp(0,15)
            d['hold0']=d['contrast'][:,0]*pp[:,1,6:7]*u/u.log1p().clamp_min(1.e-5)
            d['g0']=torch.full_like(u,gain/15)
            d['full']=mod.T(ll[sl])
            features=d['f']
            for kind,(m,loc,scale) in models.items():
                d['f']=((features-loc)/scale).clamp(-5,5)
                mu,w,logits,_,_=m(d,kind)
                out[kind].append((mu.double()*w.double()[:,:,None]).sum(1).numpy())
                if kind=='full':
                    out['prior'].append((mu.double()*logits.softmax(1).double()[:,:,None]).sum(1).numpy())
    return {k:np.concatenate(v) for k,v in out.items()}


def predictions(frozen,hold,x,new,ll,original_new,meta):
    mod=load_head_module()
    gain=json.loads((EVIDENCE/'evidence_summary.json').read_text())['log_dose_gain']
    ref=ROOT/'resiworld_compensation_20261217'/'panel.npz'
    late,early={},{}
    checks={}
    score=[]
    def emit(bank,key,val):
        assert val.shape==(N,8) and np.isfinite(val).all()
        bank.setdefault(key,[]).append(val.astype('d',copy=False))
    for seed in SEEDS:
        with np.load(frozen/f'seed{seed}.npz') as z:
            for key in ('base','gru','ehr'):
                emit(late,key,z[key])
            original=(z['path_fact'].astype('d')*z['original'].astype('d')[:,:,None]).sum(1)
            emit(late,'original',original)
        with np.load(ref) as z:
            for key in ('GRU','EHR'):
                emit(early,key.lower(),z[f'{key}_{seed}'])
        with np.load(EVIDENCE/'private'/f'pred{seed}.npz') as z:
            for kind,key in [('full','full'),('fixed','fixed'),('full','prior')]:
                w=z['full_prior' if key=='prior' else kind+'_w'][hold].astype('d')
                mu=z[kind+'_mu'][hold].astype('d')
                emit(late,key,(mu*w[:,:,None]).sum(1))
        for k,v in new_baselines(mod,seed,x,new,ll,hold,gain).items():
            emit(early,k,v)
        with np.load(HERE/'private'/f'clinical{seed}.npz') as z:
            for panel,bank,ext in [('late',late,''),('early',early,'_new')]:
                for k in ARMS:
                    a=z[k+ext].astype('d')
                    if k=='full':
                        b=bank[k][-1]
                        assert_close(a,b)
                        checks[f'{panel}_{seed}']=float(np.max(np.abs(a-b)))
                    else:
                        emit(bank,k,a)
            a=z['score'].reshape(-1)
            assert a.shape==(N,) and np.isfinite(a).all()
            score.append(a.astype('d'))
    with np.load(ref) as z:
        for k in ('GRU','EHR'):
            # Reproduce the archive's native float32 averaging exactly. Score in float64 below.
            orig=np.stack(early[k.lower()]).astype(z[k].dtype)
            np.testing.assert_array_equal(orig.mean(axis=0),z[k])
    emit(early,'original',original_new) # only the ensemble archived at new-dose input
    meta['max_abs_error_full_normalized']=checks
    return ({k:np.stack(v) for k,v in late.items()},
            {k:np.stack(v) for k,v in early.items()},np.mean(score,axis=0))

def bootstrap(values,i):
    # One shared patient resample across every model, seed and contrast in this group.
    rng=np.random.default_rng(RNG+i)
    n=len(values)
    rows=[]
    for _ in range(BOOT//100):
        idx=rng.integers(n,size=(100,n))
        cnt=np.bincount((idx+np.arange(100)[:,None]*n).ravel(),minlength=n*100).reshape(100,n)
        rows.append((cnt@values)/n)
    return np.concatenate(rows)


def evaluate_group(i,g,mask,p,y,bank,score,metrics,pairs):
    keep=mask.any(1)
    ids,inv,c=np.unique(p[keep],return_inverse=True,return_counts=True)
    n=len(ids)
    meta=dict(group=g,panel='new_30_60min_before_next' if g=='early' else 'recorded_2_4h',
              patients=n,origins=int(keep.sum()),observed_slots=int(mask.sum()))
    slots=mask.sum(1)[keep]
    def patient(values):
        return np.bincount(inv,weights=values[keep],minlength=n)/c
    def avg(v):
        event=np.where(mask,v,0.).sum(1)
        return np.bincount(inv,weights=event[keep]/slots,minlength=n)/c
    shifts={}
    def movement(a,b):
        key=(a,b)
        if key not in shifts:
            d=np.abs(ensemble[a]-ensemble[b])*15
            dmax=np.where(mask,d,0.).max(1)
            shifts[key]=dict(mean_abs_shift=float(avg(d).mean()),
                changed_fraction=float(avg(d>EPS).mean()),
                changed_origin_fraction=float(patient(dmax>EPS).mean()),
                shift_gt_0_1_fraction=float(avg(d>.1).mean()),
                shift_gt_1_fraction=float(avg(d>1.).mean()))
        return shifts[key]
    ensemble={k:v.mean(0,dtype=float) for k,v in bank.items()}
    loss={k:avg(np.abs(v-y)*15) for k,v in ensemble.items()}
    per_seed={k:np.array([avg(np.abs(z-y)*15).mean() for z in v])
              for k,v in bank.items() if len(v)==3}
    names=list(loss)
    mae=np.column_stack(list(loss.values()))
    boot=bootstrap(mae,i)
    def seeds(k,pair=False):
        return {f'seed{s}':float(per_seed[k][j]-(per_seed['joint'][j] if pair else 0.))
                if k in per_seed else '' for j,s in enumerate(SEEDS)}
    joint=names.index('joint')
    for j,k in enumerate(names):
        lo,hi=np.quantile(boot[:,j],[.025,.975])
        metrics.append(dict(**meta,model=k,mae=float(mae[:,j].mean()),lo95=float(lo),hi95=float(hi),
                            **seeds(k),**movement(k,'full'),mean_score=float(patient(score).mean())))
        if k=='joint':
            continue
        d=mae[:,j]-mae[:,joint]
        lo,hi=np.quantile(boot[:,j]-boot[:,joint],[.025,.975])
        move=movement(k,'joint')
        assert abs(d.mean())<=move['mean_abs_shift']+1.e-8
        pairs.append(dict(**meta,ref=k,model='joint',estimate=float(d.mean()),lo95=float(lo),hi95=float(hi),
                          ref_mae=float(mae[:,j].mean()),joint_mae=float(mae[:,joint].mean()),
                          gain_pct=float(d.mean()/mae[:,j].mean()*100),**seeds(k,True),**move))
    known={
        'all':dict(full=8.0554636052,fixed=8.0530390492,prior=8.053506721,original=8.061802165,
                   gru=8.0983954681,ehr=8.1638209633,base=8.0666565588),
        'early':dict(full=7.0180711288,fixed=7.0185912893,prior=7.0177074787,original=7.053658053,
                     gru=7.0974588779,ehr=7.1625709693),
        'reduced':dict(full=7.7764218332),'stopped':dict(full=9.0730148615),'increased':dict(full=7.8590519486)}
    for k,target in known.get(g,{}).items():
        assert abs(loss[k].mean()-target) < TOL, (g,k,'archived MAE mismatch')
    print(g,n,meta['origins'],{k:round(float(loss[k].mean()),6) for k in ARMS},flush=True)


def main():
    checks=dict(seeds=list(SEEDS),bootstrap_replicates=BOOT,bootstrap_rng_base=RNG,
        interval='paired patient percentile, fixed fitted models, unadjusted',
        pair_direction='reference MAE minus joint MAE, positive favors joint',
        unit='mmHg',aggregation='mean seed predictions, observed horizons, origins within patient, patients',
        shift_definition='Metrics vs full, pairs vs joint. Ensemble shifts over the scored horizons.',
        changed_fraction='patient-averaged proportion of scored horizons exceeding the numerical threshold',
        changed_origin_fraction='patient-averaged proportion of origins with any scored horizon over threshold',
        threshold_mmhg=EPS,early_original='original_new only has an ensemble archive',
        score='diagnostic only, not a label, not used for selection')
    frozen,hold,p,x,y,new,ll,masks,original_new=load_panels(checks)
    late,early,scores=predictions(frozen,hold,x,new,ll,original_new,checks)
    rows,pairs=[],[]
    for i,(g,mask) in enumerate(masks.items()):
        evaluate_group(i,g,mask,p,y,early if g=='early' else late,scores,rows,pairs)
    checks.update(metrics=len(rows),pairs=len(pairs),archived_mae_checks=True)
    dst=HERE/'results'
    dst.mkdir(parents=True,exist_ok=True)
    save(dst/'internal_metrics.csv',rows)
    save(dst/'internal_pairs.csv',pairs)
    (dst/'internal_check.json').write_bytes((json.dumps(checks,indent=2,allow_nan=False)+'\n').encode('utf8'))


if __name__=='__main__':
    main()
