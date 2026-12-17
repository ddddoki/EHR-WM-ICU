import time,sys,os
from pathlib import Path
from gain import *
os.umask(0o077)
seed=int(sys.argv[1]);t.set_num_threads(2);t.set_num_interop_threads(1)
assert t.cuda.is_available()
t.backends.cuda.matmul.allow_tf32=False
v=dict(np.load('data.npz'));start=time.time()
def cu(z):return t.as_tensor(z,device='cuda')
def empty(n):return np.zeros((4,len(EPOCHS),n,8),dtype='f')
oof=empty(len(v['y']));full=empty(len(v['test_g']))
for f in range(4):
    tr=v['fold']!=f;val=~tr if f<3 else slice(None)
    ix=v['pairs'].astype(int);assert (v['fold'][ix[:,0]]==v['fold'][ix[:,1]]).all()
    ids=ix[tr[ix[:,0]]].copy();ids[:,:2]=(tr.cumsum()-1)[ids[:,:2]]
    scale={}
    for k in ('x','e'):
        u=v[k][tr];scale[k]=(u.mean(0),u.std(0).clip(.05))
    def features(pre,idx):
        def get(k):
            a=v[pre+k][idx]
            if k in scale:a=((a-scale[k][0])/scale[k][1]).clip(-5,5)
            return cu(a)
        return [get(k) for k in ('x','e','g','du','base')]
    X=features('',tr);Z=features('test_' if f==3 else '',val)
    args=[cu(v[k][tr]) for k in ('y','b','ow','w')]+[cu(ids)]
    for h,name in enumerate(ARMS):
        t.manual_seed(seed)
        m=Gain().cuda();opt=t.optim.AdamW(m.parameters(),lr=.008,weight_decay=.03)
        for epoch in range(1,81):
            opt.zero_grad()
            z,reg=m(*X,h>=2)
            loss=objective(z,*args,h%2)+reg
            loss.backward();t.nn.utils.clip_grad_norm_(m.parameters(),2.);opt.step()
            if epoch not in EPOCHS:continue
            with t.no_grad():u=m(*Z,h>=2)[0].cpu().numpy()
            k=EPOCHS.index(epoch)
            if f<3:oof[h,k,val]=u
            else:
                full[h,k]=u
                t.save(dict(state=m.state_dict(),scale={key:tuple(t.Tensor(g) for g in value) for key,value in scale.items()}),f'{seed}_{name}_{epoch}.pt')
        print(seed,f,name,round(time.time()-start,1),float(loss.detach()),flush=True)
assert np.isfinite(oof).all() and np.isfinite(full).all()
# Rebuild outputs from full-precision increments.
np.savez_compressed(f'pred_{seed}.npz',oof=(oof-v['base']).astype('f'),full=(full-v['test_base']).astype('f'))
print('DONE',seed,time.time()-start)
