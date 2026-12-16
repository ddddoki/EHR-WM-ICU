from cohort import cohort,H,B,OLD,F,wts
from memory import *
from scipy.special import logit
from pathlib import Path
from sklearn.metrics import roc_auc_score
import json,sys
root=Path(__file__).resolve().parent
def dataset(s):
    a,d,m,v,pairs=cohort(s)
    idx=np.concatenate([np.load(B/'csd_full_revision_20261205'/f'f{f}_s1203/traj_oof.npz')['index'] for f in range(3)]) if s=='dev' else np.arange(len(m))
    store=np.load(root/f'past_{s}.npz')
    np.testing.assert_equal(store['check'],np.load(F/f'land_{s}.npz')['check'])
    lookup=np.full(max(idx)+1,-1)
    lookup[idx[m]]=np.arange(m.sum())
    z=store['rows'];z[:,0]=lookup[z[:,0].astype(int)]
    rows=thin(z[z[:,0]>=0])
    times=np.load(H/f'gaps_{s}.npz')['hours'][idx[m]]
    prior=logit(np.load(B/'resiworld_hierarchical_20261216/baseline_recover.npz')[s][m].clip(.001,.999))
    T=v['threshold'];e=T-(a['raw'][m,1]*15+75)
    gap=((a['indexmu'][m,3:]*15+75)-T[:,None])/10
    x=np.c_[prior,gap.mean(1),e/10].astype('f').astype(float)
    return dict(p=v['p'],y=v['recover'].astype(float),fold=v['fold'],rows=rows,
                x=np.c_[x,np.ones(len(x))],times=times,clean=v['clean'],pairs=pairs)
def fitdata(dev,other=None):
    p=dev['p'];y=dev['y'];fold=dev['fold'];x=dev['x'];r=dev['rows'].copy()
    w=wts(p,np.arange(len(p)))
    i=r[:,0].astype(int)
    unique=np.unique(np.c_[p[i],np.round(dev['times'][i]-r[:,1],6)],axis=0,return_index=True)[1]
    if other is not None:
        r2=other['rows'].copy();r2[:,0]+=len(y)
        r=np.vstack([r,r2]);x=np.vstack([x,other['x']])
        fold=np.r_[fold,np.full(len(other['p']),3)]
        y=np.r_[y,np.full(len(other['p']),np.nan)];w=np.r_[w,np.zeros(len(other['p']))]
    for f in ([3] if other else range(3)):
        tr=fold!=f
        assert not np.isnan(y[tr]).any()
        keep=unique[tr[i[unique]]]
        ref=reference(r,keep)
        b=logistic(x[tr],y[tr],w[tr])
        yield r,ref,y,w,tr,x@b,b
def write(name,d):
    (root/name).write_text(json.dumps(d,indent=2,default=lambda z:z.item(),allow_nan=False))
def select(dev):
    y=dev['y'];p=dev['p'];i,j=dev['pairs']['matched']['ids'].T
    pw=wts(p[i],np.arange(len(i)));wt=wts(p,np.arange(len(p)))
    def score(z):
        return dict(auc=roc_auc_score(y,z,sample_weight=wt),brier=np.average((y-z)**2,weights=wt),
            matched=np.average((z[i]>z[j])+.5*(z[i]==z[j]),weights=pw))
    base=np.zeros(len(y));allp={}
    for r,ref,y,w,tr,a,b in fitdata(dev):
        base[~tr]=expit(a[~tr])
        for h in [12,48,120]:
            X=memory(r,len(y),ref,h,'longitudinal')
            for lam in [.003,.03,.3]:
                z,_=update(X,tr,y,w,a,lam)
                allp.setdefault((h,lam),np.zeros(len(y)))[~tr]=z[~tr]
    anchor=score(base)
    grid=[dict(half=h,penalty=l,**score(z)) for (h,l),z in allp.items()]
    ok=[v for v in grid if v['auc']>=anchor['auc']-.002 and v['brier']<=anchor['brier']+.002]
    best=max(ok,key=lambda v:(v['matched'],-v['brier'])) if ok else min(grid,key=lambda v:v['brier'])
    print(anchor,best,len(ok),flush=True)
    write('selection.json',dict(anchor=anchor,choice=best,eligible=len(ok),grid=grid))
def test(dev,ev):
    setting=json.loads((root/'selection.json').read_text())['choice']
    r,ref,y,w,tr,a,b=next(fitdata(dev,ev))
    scores={'Logistic':expit(a[~tr])}
    coef=dict(anchor=b.tolist(),early=ref[0].tolist(),rebound=ref[1].tolist())
    for mode in ['context','static','last','recent','longitudinal','stable']:
        X=memory(r,len(y),ref,setting['half'],mode)
        z,theta=update(X,tr,y,w,a,setting['penalty'])
        scores[mode]=z[~tr];coef[mode]=theta.tolist()
        assert np.array_equal(z[X[:,0]==0],expit(a[X[:,0]==0]))
    old=np.load(OLD/'checks.npz')['1203_Margin']
    print('anchor maximum difference',abs(old-scores['Logistic']).max())
    assert abs(old-scores['Logistic']).max()<1.e-4
    np.savez_compressed(root/'predictions.npz',**scores)
    write('weights.json',coef)
if __name__=='__main__':
    dev=dataset('dev')
    if sys.argv[1]=='selection':select(dev)
    else:test(dev,dataset('reserved'))
