"""Post hoc MIMIC score necessity check. No refitting, no changes to locked arms."""
from clinical_gate import *
import csv
@t.no_grad()
def main():
    z=np.load(PRE/'events.npz');ho=z['part']==2
    y=z['y'][ho,3:].astype(float);x=T(z['x'][ho]);a=T(z['a'][ho])
    pid=z['pid'][ho];ll=T(np.load(OLD/'private/evidence.npz')['full'][ho])
    ok=np.isfinite(y).any(1)&(arr(x[:,-1,8])==0)
    ids=np.where(ok)[0];pat=pid[ids]
    _,j,c=np.unique(pat,return_inverse=True,return_counts=True)
    assert len(ids)==22789 and len(c)==1707
    rng=np.random.default_rng(181260)
    def donor():
        perm=np.arange(len(ok));order=np.lexsort((rng.random(len(pat)),pat))
        d=np.roll(order,rng.integers(c.max(),len(pat)-c.max()+1))
        assert (pat[order]!=pat[d]).all()
        perm[ids[order]]=ids[d]
        return t.as_tensor(perm,device='cuda')
    shifts=[donor() for _ in range(20)]
    ys=[];deltas=[];s0=[]
    for seed in SEEDS:
        ck=t.load(P/f'locked{seed}.pt',map_location='cuda',weights_only=True)
        d=batchdata(seed,x,a,T(np.load(PRE/f'cache{seed}.npz')['p'][ho]),ll)
        q,sv=predict(d,ck);s0.append(arr(sv))
        pred=dot(q['joint'],d['u'])
        np.testing.assert_allclose(arr(pred),np.load(P/f'clinical{seed}.npz')['joint'],atol=1e-6)
        aux=ck['joint'];m=net(64,4);m.load_state_dict(aux['model']);m.eval()
        def changed(s):
            g=Z(inputs(d,s[:,None],'joint'),aux['stats'])
            w=update(d['q'],d['r'],m(g))
            return dot(w,d['u']),.5*(q['joint']-w).abs().sum(1)
        tmp=[(pred,t.zeros_like(sv)),(dot(q['full'],d['u']),.5*(q['joint']-q['full']).abs().sum(1)),
            changed(aux['stats'][0][46].expand_as(sv))]+[changed(sv[k]) for k in shifts]
        ys.append(arr(t.stack([w[:,3:] for w,h in tmp])))
        deltas.append(arr(t.stack([h for w,h in tmp])))
    pred=np.mean(ys,0,dtype=float)[:,ids];y=y[ids]
    def patient(v):
        return np.stack([np.bincount(j,weights=row)/c for row in v])
    loss=patient(15*np.nanmean(abs(pred-y[None]),-1))
    disp=np.where(np.isfinite(y)[None],15*abs(pred-pred[0]),np.nan)
    move=patient(np.nanmean(disp,-1))
    tv=patient(np.mean(deltas,0)[:,ids])
    risk=np.stack([loss[i]-loss[0] for i in [1,2]]+[loss[3:].mean(0)-loss[0]],1)
    rng=np.random.default_rng(181270)
    draws=np.stack([risk[rng.integers(len(c),size=len(c))].mean(0) for _ in range(5000)])
    rows=[]
    for i,(name,s) in enumerate([('full',[1]),('mean_score',[2]),('permuted_score',range(3,len(pred)))]):
        lo,hi=np.quantile(draws[:,i],[.025,.975])
        rows.append(dict(ref=name,model='joint',mae=loss[s].mean(),gain=risk[:,i].mean(),lo95=lo,hi95=hi,
            mean_abs_shift=move[s].mean(),mean_weight_tv=tv[s].mean(),
            mean_joint_mae=loss[0].mean(),repeats=len(s)))
        print(name,*[round(v,8) for v in (risk[:,i].mean(),lo,hi,move[s].mean(),tv[s].mean())],flush=True)
    with (OUT/'diagnosis.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n');w.writeheader();w.writerows(rows)
if __name__=='__main__':main()
