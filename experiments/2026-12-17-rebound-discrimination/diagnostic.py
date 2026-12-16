from pathlib import Path
import numpy as np,torch as t,time,sys,os,json
from sklearn.metrics import roc_auc_score
from diagnostic_net import Rebound,MODES
os.umask(0o077)
seed=int(sys.argv[1]);H=Path(sys.argv[2]);root=Path(__file__).resolve().parent
tic=time.time();t.set_num_threads(2)
a=dict(np.load(H/'tensors.npz'))
assert t.cuda.is_available()
def cu(v):return t.as_tensor(v,dtype=t.float32,device='cuda')
def fit(mode,select,n):
    t.manual_seed(seed);g=t.Generator().manual_seed(seed)
    tr=a['fold']!=2 if select else np.ones(len(a['fold']),bool)
    v=~tr;pre='' if select else 'test_'
    x=a['x'];u=np.nanmean(x[tr],0);s=np.nanstd(x[tr],0).clip(.001)
    def features(i,prefix):
        z=np.nan_to_num((a[prefix+'x'][i]-u)/s).clip(-5,5)
        return [cu(z)]+[cu(a[prefix+k][i]) for k in ('base','early','logit')]
    train=features(tr,'')+[cu(a[k][tr]) for k in ('y','obs','target','wt')]
    test=features(v if select else slice(None),pre)
    model=Rebound(x.shape[1],mode).cuda()
    opt=t.optim.AdamW(model.parameters(),lr=.0025,weight_decay=.04)
    scores=[]
    for ep in range(1,n+1):
        model.train()
        for j in t.randperm(len(train[0]),generator=g).cuda().split(1024):
            batch=[b[j] for b in train]
            loss=model.objective(model(*batch[:4]),*batch[4:])
            opt.zero_grad();loss.backward();t.nn.utils.clip_grad_norm_(model.parameters(),1.);opt.step()
        if select:
            model.eval()
            with t.no_grad():
                pr=model(*test)[0].sigmoid().cpu().numpy()
            scores.append(float(roc_auc_score(a['y'][v],pr,sample_weight=a['wt'][v])))
    if select:return int(np.argmax(scores)+1),max(scores)
    model.eval()
    t.save(dict(model=model.state_dict(),epoch=n,mean=cu(u),std=cu(s)),root/f'{mode}_{seed}.pt')
    with t.no_grad():
        l,mu,neg,pos,hz=model(*test)
        assert (pos>neg).all() and t.isfinite(l).all()
        return l.sigmoid().cpu().numpy(),hz.sigmoid().cpu().numpy()
out={}
for mode in MODES:
    n=int(np.load(H/f'out{seed}.npz')['ep_Full']) if mode!='Init' else 0
    auc=None
    z,hz=fit(mode,False,n)
    out[mode]=z;out['ep_'+mode]=np.array(n)
    if mode in ['Full','Time']:out['haz_'+mode]=hz
    print(mode,seed,n,auc,round(time.time()-tic,1),flush=True)
from scipy.special import expit
from scipy.optimize import minimize
x=lambda pre:np.c_[a[pre+'logit'],a[pre+'base'].mean(1),a[pre+'early']]
for m,d in [('Recal',1),('Margin',3)]:
    u=x('')[:,:d].astype(float);v=x('test_')[:,:d].astype(float)
    def score(b):
        l=u@b[:-1]+b[-1]
        return np.mean(a['wt']*(np.logaddexp(0,l)-l*a['y']))
    b=minimize(score,np.zeros(d+1)).x
    out[m]=expit(v@b[:-1]+b[-1])
    print(m,b)
np.savez(H/f'diag{seed}.npz',**out)
print('DONE')
