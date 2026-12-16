"""Additional development pairs only. Fixed epoch and rank weight, same test."""
from rank import *
from pathlib import Path
import sys,os,json,time
os.umask(0o077);t.set_num_threads(2)
H=Path(sys.argv[1]);a=dict(np.load(H/'tensors.npz'));tic=time.time()
def cu(v):return t.as_tensor(v,device='cuda',dtype=t.float32)
i=a['pos'].astype(int);j=a['neg'].astype(int)
x,y,w=a['anchor'],a['y'],a['weight'].astype(float)
assert len(i)==4367 and np.all(y[i]>y[j])
pw=a['pairwt'].astype(float)
coef=logistic(x,y,w,i,j,pw,0.)
u=a['features'];m=np.nanmean(u,0);sd=np.nanstd(u,0).clip(.001)
def feats(prefix):
    z=np.nan_to_num((a[prefix+'features']-m)/sd).clip(-5,5)
    return cu(z),cu(a[prefix+'innovation']),cu(a[prefix+'margin']),cu(a[prefix+'anchor']@coef[:3]+coef[3])
tr=feats('');te=feats('test_')
args=cu(y),cu(w),cu(i).long(),cu(j).long(),cu(pw)
res={}
for seed in [1203,1204,1205]:
    old=dict(np.load(H/f'out{seed}.npz'))
    for lam in (0.,.1):
        t.manual_seed(seed)
        model=DynamicScore(u.shape[1]).cuda()
        opt=t.optim.AdamW(model.parameters(),lr=.004,weight_decay=.04)
        for epoch in range(10):
            model.train();opt.zero_grad()
            loss=objective(model(*tr),*args,lam)
            loss.backward();t.nn.utils.clip_grad_norm_(model.parameters(),1.);opt.step()
        model.eval()
        with t.no_grad():pred=model(*te).sigmoid().cpu().numpy()
        if not lam:np.testing.assert_allclose(pred,old['reserved'][0,EPOCHS.index(10)],atol=2e-6)
        else:res[str(seed)]=pred
    print(seed,time.time()-tic,flush=True)
np.savez(H/'coeff.npz',**res)
print('DONE')
