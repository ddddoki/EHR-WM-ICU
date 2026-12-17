"""Inference only, private arrays must stay under the secure input root."""
import os, sys, math, time, argparse
from pathlib import Path

os.umask(0o077)
import numpy as np
import torch

arg=argparse.ArgumentParser()
for opt in ("core","input","frozen","baseline","ehr","private"):
    arg.add_argument("--"+opt, type=Path, required=True)
arg.add_argument("--cpu", action="store_true")
args=arg.parse_args()
sys.path.insert(0,str(args.core))
from net import Paths

dev="cpu" if args.cpu else "cuda"
torch.set_num_threads(2)
seeds=(1203,1204,1205)
tic=time.monotonic()
def log(*s):
    print(round(time.monotonic()-tic,1),*s,flush=True)

def eligibility(x):
    """Causal historical snapshots. A completed window is four elapsed cells."""
    dose=x[:,:,9]
    d=np.diff(dose,axis=1)
    known=(x[:,1:,33]==0)&(x[:,:-1,33]==0)
    stamp=(x[:,1:,12]*1440<30.0001)&(np.abs(x[:,1:,11])>1e-5)
    changed=(np.abs(d)>1e-5)&known&stamp&(np.abs(d-x[:,1:,11])<1e-4)
    stable=known&~stamp&(np.abs(d)<=1e-5)
    copressor=(np.abs(np.diff(x[:,:,10],axis=1))<=1e-5)
    ok=(changed|stable)&copressor
    map_age=30-1440*x[:,:,18]
    map_valid=(map_age>1e-3)&(x[:,:,17]>0)&(x[:,:,19]>0)
    idx=np.full(len(x),-1,int)
    strict=idx.copy()
    n_obs=np.zeros(len(x),int)
    for j in range(32,45):
        # Causal time of last known rate change within the anchor bin.
        after=(map_age[:,j]>(30-1440*x[:,j,12]).clip(0,30)+1e-3)
        visible=map_valid[:,j:j+4].copy()
        visible[:,0]&=after
        n=visible.sum(1)
        cand=changed[:,j-1]&ok[:,j-1:j+3].all(1)&(n>0)
        idx[cand]=j
        n_obs[cand]=n[cand]
        strict[cand&(n==4)]=j
    quiet=(x[:,-1,12]*1440>=120-1e-3)&(x[:,-5:,33]==0).all(1)&(np.abs(d[:,-4:])<1e-5).all(1)
    return idx, strict, quiet, n_obs

def local_scores(m,x,z,j):
    """Frozen one-step likelihood. Within-bin rate is duration-averaged to measurement."""
    total=0
    old_total=0
    for r in range(4):
        t=j+r
        obs=x[:,t]
        age=(30-1440*obs[:,[14,18]]).clamp(0,30)
        valid=(age>1e-3)&(obs[:,[13,17]]>0)&(obs[:,[15,19]]>0)
        change_min=(30-1440*obs[:,12]).clamp(0,30)
        if not r:
            valid=valid&(age>change_min[:,None]+1.e-3)
        u0=x[:,t-1:t,9:11]
        u1=x[:,t:t+1,9:11]
        prior,beta,mu0,var0=m.components(z[:,t-1],x[:,:t],u0,age)
        if not r:
            start=prior
        for c in (0,1):
            # Snapshot proxy. Only approximate rates before each recorded measurement,
            # never use the end-of-bin rate for the pre-change part of the bin.
            fraction=(1-change_min/age[:,c].clamp_min(1.e-3)).clamp(0,1)
            u=u0+(u1-u0)*fraction[:,None,None]
            _,_,mu1,var1=m.components(z[:,t-1],x[:,:t],u,age[:,c:c+1])
            def score(mu,var):
                e=obs[:,c,None,None]-mu
                ll=torch.logsumexp(beta[:,None]-.5*(var.log()+e.square()/var+math.log(2*math.pi)),-1)
                return ll*valid[:,c,None]*math.exp((r-3)/4)
            total=total+score(mu1[:,0,:,:,c],var1[:,0,:,:,c])
            old_total=old_total+score(mu0[:,c,:,:,c],var0[:,c,:,:,c])
    return start,total,old_total

@torch.inference_mode()
def run():
    args.private.mkdir(mode=0o700,exist_ok=True,parents=True)
    rows=[]
    for f in sorted(args.input.glob("part*.npz")):
        with np.load(f) as z:
            if "sx" in z:
                rows.append(tuple(z[k] for k in ("sx","sp","sy","st","sa")))
    X,P,Y,T,A=map(np.concatenate,zip(*rows))
    del rows
    idx,strict,quiet,nobs=eligibility(X)
    sel=(X[:,-1,33]==0)&np.isfinite(Y[:,3:,1]).any(1)
    assert len(P)==23060 and sel.sum()==22789 and len(np.unique(P[sel]))==1707
    assert X.shape[1:]==(48,34)
    log("eligible",int((sel&(idx>=0)).sum()),"strict",int((sel&(strict>=0)).sum()))
    np.savez(args.private/"sample.npz",p=P,y=Y[:,:,1],typ=T,sel=sel,idx=idx,strict=strict,
             quiet=quiet,nobs=nobs,dose=X[:,-1,9])
    for seed in seeds:
        m=Paths()
        m.load_state_dict(torch.load(args.core/f"f3_s{seed}/path.pt",map_location="cpu",weights_only=True))
        m.to(dev).eval()
        with np.load(args.frozen/f"private_{seed}.npz") as zz:
            for k,v in (("pid",P),("y",Y),("typ",T),("dose",X[:,-1,9]),("known",X[:,-1,33]==0)):
                np.testing.assert_equal(v,zz[k])
            reference=zz["alpha"].copy()
            original=zz["map_fact"].copy()
            priormean=zz["original_prior"][:,1].copy()
            uniformmean=zz["original_uniform"][:,1].copy()
            base=zz["base"][:,1].copy()
        with np.load(args.ehr/f"EHR_{seed}/reserved.npz") as zz:
            ehr=zz["s"][:,:,1].copy()
        with np.load(args.baseline/f"GRU_{seed}.npz") as zz:
            gru=zz["pred"][:,:,1,1].copy()
        assert original.shape==ehr.shape==gru.shape==(23060,8)
        d={}
        def append(k,v):
            d.setdefault(k,[]).append(v.detach().cpu().numpy())
        xall=torch.as_tensor(X,dtype=torch.float32,device=dev)
        states=[]
        for t in range(0,len(X),512):
            sl=slice(t,t+512)
            x=xall[sl]
            z=m.m1.states(x)
            states.append(z)
            a=torch.as_tensor(A[sl],dtype=torch.float32,device=dev)
            w=m.evidence(x,z)[0]
            fact=m.forecast(x,a,z,w)
            append("check",(fact[0].exp()[:,:,None]*fact[1][:,:,1]).sum(1))
            append("original",w.exp())
            prior=m.components(z[:,-5],x[:,:-4],x[:,-5:-4,9:11],x.new_full((len(x),1),30.))[0]
            append("prior",prior.softmax(1))
            for label,action in (("fact",a),("maintain",x[:,-1:,9:11].expand(-1,8,-1).clone()),
                                  ("stop",x[:,-1:,9:11].expand(-1,8,-1).clone())):
                if label=="stop":
                    action[:,:,0]=0
                lw,mu,_=fact if label=="fact" else m.forecast(x,action,z,w)
                mm=mu[:,:,1].reshape(-1,4,8,8)
                path=(lw.reshape(-1,4,8).softmax(2)[:,:,:,None]*mm).sum(2)
                append("path_"+label,path)
        out={k:np.concatenate(v).astype(float) for k,v in d.items()}
        np.testing.assert_allclose(reference,out["original"],atol=5e-5,rtol=5e-5)
        np.testing.assert_allclose(original,out.pop("check"),atol=5e-5,rtol=5e-5)
        out["uniform"]=np.full_like(out["original"],.25)
        for key,truth in (("original",original),("prior",priormean),("uniform",uniformmean)):
            np.testing.assert_allclose((out[key][:,:,None]*out["path_fact"]).sum(1),truth,atol=5e-5,rtol=5e-5)
        log(seed,"frozen checks passed")
        zall=torch.cat(states)
        for k in ("event","event_hold","event_prior","evidence_only","strict_event"):
            out[k]=out["original"].copy()
        for j in range(32,45):
            ii=np.where((idx==j)|(strict==j))[0]
            for t in range(0,len(ii),512):
                b=ii[t:t+512]
                x,z=xall[b],zall[b]
                prior,ll,held=local_scores(m,x,z,j)
                fixed=out["prior"][b]
                scores={"event":prior+ll,"event_hold":prior+held,"event_prior":prior,
                        "evidence_only":torch.as_tensor(np.log(fixed.clip(1e-30)),device=dev)+ll,
                        "strict_event":prior+ll}
                for k,val in scores.items():
                    ok=(strict[b]==j) if k=="strict_event" else (idx[b]==j)
                    out[k][b[ok]]=val.softmax(1).cpu().numpy()[ok]
        out.update(base=base,gru=gru,ehr=ehr)
        for k,v in out.items():
            assert np.isfinite(v).all(),k
        np.savez(args.private/f"seed{seed}.npz",**out)
        log(seed,"finished")
    log("completed")
if __name__=="__main__":
    run()
