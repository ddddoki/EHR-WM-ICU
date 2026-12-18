"""Exploratory test of whether the correction matches the history.
Observed: hold timing and noise fixed. Full: additionally condition on latent feedback and gain-variation stratum.
"""
from fresh import P,OUT,SEEDS,tr,EQ,load,extract,get,start
from learn import Residual,strength
import assess as ev,torch as t,numpy as np
@t.no_grad()
def main():
    start();rows=[]
    for ix,part in enumerate(['confirm',*ev.PANELS]):
        items={'pair_l1':[],'single_l1':[]}
        for seed in SEEDS:
            if part=='confirm':
                with np.load(P/f'confirm_{seed}.npz') as z:f={k:t.from_numpy(z[k]) for k in z.files}
            else:f=ev.inputs(part,seed)
            y=f['y'].numpy().astype(float)
            h=load(tr.Heads(),EQ/f'E_{seed}.pt')
            w,x,u=extract(f,h);r=strength(f)
            ck=t.load(P/f'model{seed}.pt',map_location='cpu',weights_only=True)
            x=((x-ck['mu'])/ck['sd']).clamp(-6,6)
            for k,src in [('pair_l1','paired'),('single_l1','ctrl')]:
                m=Residual(x.shape[1],'projected')
                m.load_state_dict(t.load(P/f'{src}{seed}.pt',map_location='cpu',weights_only=True)[k]);m.eval()
                items[k].append((w,r,m.correction(x),m,u))
        n=len(y)//16
        for k,gates in items.items():
            p=np.stack([ev.output(m.route(w,r,d),u) for w,r,d,m,u in gates])
            err=ev.errors(p,y,n)
            full=ev.shifts(gates,y,n,55000+ix) if part!='none' else err.copy()
            rng=np.random.default_rng(57200+ix)
            buckets=[np.concatenate([np.arange(n)+i*n for i,(_,t0,s,_) in enumerate(ev.DESIGN) if t0==time and s==noise])
                     for time in ['old','recent'] for noise in [.2,.6]]
            assert len(set(np.concatenate(buckets)))==len(y)
            obs=[]
            for j in range(20 if part!='none' else 1):
                idx=np.empty(len(y),dtype='int64')
                for bucket in buckets:
                    perm=rng.permutation(bucket);idx[perm]=np.roll(perm,1)
                assert not (idx==np.arange(len(y))).any()
                pred=np.stack([ev.output(m.route(w,r,d[idx]),u) for w,r,d,m,u in gates])
                obs.append(ev.errors(pred,y,n))
            for ref,b in [('observed',np.mean(obs,0)),('full',full)]:
                for g,s in ev.groups.items():
                    a=b[0].mean(1)@s;c=err[0].mean(1)@s
                    rows.append([part,k,ref,g,a,c,100*(a-c)/a,*ev.diff(b-err,s)])
                    if g=='all':print(part,k,ref,round(100*(a-c)/a,4),flush=True)
    ev.dump('matching',['panel','method','shuffle','group','mae_shuffled','mae_method','gain_pct','gain','lo95','hi95','gain1203','gain1204','gain1205'],rows)
if __name__=='__main__':main()
