from rank import *
from pathlib import Path
import sys,os,time
os.umask(0o077)
seed=int(sys.argv[1]);H=Path(sys.argv[2]);root=Path(__file__).resolve().parent
start=time.time();t.set_num_threads(2)
a=dict(np.load(H/'tensors.npz'));assert t.cuda.is_available()
def cu(v):return t.as_tensor(v,device='cuda',dtype=t.float32)
pos=a['pos'].astype(int);neg=a['neg'].astype(int)
assert np.all(a['fold'][pos]==a['fold'][neg])
n=len(a['y']);nt=len(a['test_anchor'])
def empty(n):return np.zeros((len(LAM),len(EPOCHS),n),dtype='f')
oof=empty(n);reserved=empty(nt);logtest=np.zeros((len(LAM),nt))
for f in (0,1,2,3):
    tr=a['fold']!=f;ev=~tr if f<3 else slice(None)
    pick=tr[pos];lookup=tr.cumsum()-1
    i=lookup[pos[pick]];j=lookup[neg[pick]];pw=a['pairwt'][pick].astype(float)
    x,y,w=a['anchor'][tr],a['y'][tr],a['weight'][tr].astype(float)
    assert np.all(y[i]>y[j]) and len(i)>0
    coef=logistic(x,y,w,i,j,pw,0.)
    u=a['features'][tr];m=np.nanmean(u,0);sd=np.nanstd(u,0).clip(.001)
    def feats(pre,sub):
        z=np.nan_to_num((a[pre+'features'][sub]-m)/sd).clip(-5,5)
        prior=a[pre+'anchor'][sub]@coef[:3]+coef[3]
        return tuple(cu(v) for v in (z,a[pre+'innovation'][sub],a[pre+'margin'][sub],prior))
    train=feats('',tr);valid=feats('test_' if f==3 else '',ev)
    assert all(t.isfinite(tensor).all() for tensor in train+valid)
    args=cu(y),cu(w),cu(i).long(),cu(j).long(),cu(pw)
    for h,lam in enumerate(LAM):
        if f==3:
            v=logistic(x,y,w,i,j,pw,lam)
            logtest[h]=expit(a['test_anchor']@v[:3]+v[3])
        t.manual_seed(seed)
        model=DynamicScore(u.shape[1]).cuda()
        opt=t.optim.AdamW(model.parameters(),lr=.004,weight_decay=.04)
        for epoch in range(1,max(EPOCHS)+1):
            model.train()
            opt.zero_grad()
            loss=objective(model(*train),*args,lam)
            loss.backward();t.nn.utils.clip_grad_norm_(model.parameters(),1.);opt.step()
            if epoch not in EPOCHS:continue
            model.eval()
            with t.no_grad():p=model(*valid).sigmoid().cpu().numpy()
            z=EPOCHS.index(epoch)
            if f==3:
                reserved[h,z]=p
                t.save(dict(net=model.state_dict(),mean=cu(m),sd=cu(sd),anchor=cu(coef)),root/f'rank_{seed}_{h}_{epoch}.pt')
            else:oof[h,z,ev]=p
    print('fold',f,len(y),len(i),round(time.time()-start,1),flush=True)
assert np.isfinite(oof).all() and oof.min()>0 and np.isfinite(reserved).all()
np.savez(H/f'out{seed}.npz',oof=oof,reserved=reserved,logtest=logtest)
print('DONE',seed,round(time.time()-start,1))
