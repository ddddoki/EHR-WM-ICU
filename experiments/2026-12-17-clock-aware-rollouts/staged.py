"""Post-hoc test: fit the pre-event state separately and expose the posterior directly at 75 min."""
from model import *
from pathlib import Path
import time,os
os.umask(0o077)
t.set_num_threads(2)
v=dict(np.load('clock.npz'))
tic=time.time()
for seed in [1203,1204,1205]:
    oof=np.empty((len(v['x']),13),dtype='f')
    for f in range(4):
        tr=v['fold']!=f
        x=v['x'][tr];mean=x.mean(0);sd=x.std(0).clip(.01)
        def features(pre,sub):
            return [t.as_tensor(q) for q in [((v[pre+'x'][sub]-mean)/sd).clip(-5,5)]+[v[pre+k][sub] for k in ['du','base','hold']]]
        train=features('',tr);val=features('',~tr) if f<3 else features('test_',slice(None))
        labels=[t.as_tensor(v[k][tr]) for k in ['y','w','ow','aux']]
        flag,offset,wt=labels[-1].unbind(1)
        t.manual_seed(seed);model=Clock()
        opt=t.optim.AdamW(model.parameters(),lr=.005,weight_decay=.04)
        for _ in range(80):
            opt.zero_grad()
            logit,loc,sd0=model.state(model.encoder(train[0])).unbind(1)
            sd1=.15+F.softplus(sd0);mu=2.5*t.tanh(loc/2.5)
            gate=F.binary_cross_entropy_with_logits(logit,flag,weight=wt)
            loss=gate+((sd1.log()+.5*((offset/10-mu)/sd1).square())*wt*flag).sum()/(wt*flag).sum()
            loss.backward();t.nn.utils.clip_grad_norm_(model.parameters(),2.);opt.step()
        for p in list(model.encoder.parameters())+list(model.state.parameters()):p.requires_grad_(False)
        opt=t.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=.003,weight_decay=.04)
        for _ in range(10):
            opt.zero_grad()
            loss=objective(model(*train,'Full'),labels,'Off')
            loss.backward();t.nn.utils.clip_grad_norm_(model.parameters(),2.);opt.step()
        with t.no_grad():
            pred,hold,logit,loc,sigma=model(*val,'Full')
            g=logit.sigmoid()
            aux=t.stack([g,g*loc,(g*sigma.square()+g*(1-g)*loc.square()).sqrt(),loc,sigma],1)
            a=t.cat([pred,aux],1).numpy()
            if f<3:oof[~tr]=a
            else:
                t.save(dict(state=model.state_dict(),mean=t.tensor(mean),sd=t.tensor(sd)),f'pre_{seed}.pt')
                np.savez_compressed(f'pre_{seed}.npz',oof=oof,index=a,hold=hold.numpy())
        print(seed,f,round(time.time()-tic,1),flush=True)
print('DONE')
