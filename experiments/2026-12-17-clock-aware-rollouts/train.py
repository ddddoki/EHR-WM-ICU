from model import *
import os,time,sys
os.umask(0o077)
t.set_num_threads(2)
assert not t.cuda.is_available()
t.backends.cuda.matmul.allow_tf32=False
seed=int(sys.argv[1])
v=dict(np.load('clock.npz'))
assert sorted(k for k in v if k.startswith('test_'))==['test_base','test_du','test_hold','test_x']
tic=time.time()
# Select on the basis of trajectory predictions only. Re-evaluate the chosen checkpoint later.
oof=np.zeros((len(ARMS),len(STEPS),len(v['x']),8),dtype='f')
for f in range(4):
    tr=v['fold']!=f
    assert tr.any()
    x=v['x'][tr]
    mean=x.mean(0);sd=x.std(0).clip(.01)
    def features(sub):
        return [t.as_tensor(q,device='cpu') for q in [((v['x'][sub]-mean)/sd).clip(-5,5),v['du'][sub],v['base'][sub],v['hold'][sub]]]
    train=features(tr);valid=features(~tr)
    labels=[t.as_tensor(v[k][tr],device='cpu') for k in ['y','w','ow','aux']]
    for j,arm in enumerate(ARMS):
        t.manual_seed(seed)
        model=Clock().cpu()
        opt=t.optim.AdamW(model.parameters(),lr=.003,weight_decay=.04)
        for step in range(1,max(STEPS)+1):
            opt.zero_grad()
            loss=objective(model(*train,arm),labels,arm)
            loss.backward()
            t.nn.utils.clip_grad_norm_(model.parameters(),2.)
            opt.step()
            if step not in STEPS:continue
            if f==3:
                t.save(dict(model=model.state_dict(),mean=t.tensor(mean),sd=t.tensor(sd)),f'{seed}_{arm}_{step}.pt')
            else:
                with t.no_grad():
                    oof[j,STEPS.index(step),~tr]=model(*valid,arm)[0].cpu().numpy()
        assert t.isfinite(loss)
        print(seed,f,arm,round(time.time()-tic,1),float(loss.detach()),flush=True)
assert np.isfinite(oof).all() and oof.max()>1
np.save(f'oof_{seed}.npy',oof)
print('DONE',seed,flush=True)
