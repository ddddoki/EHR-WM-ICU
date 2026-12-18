"""Follow-up development on earlier panels. Signal from historical gate + predicted step-kernel sensitivity."""
from score import *
from route import signals,Z,network,fit
def kernel_features(model,f,q,p):
    # Four step kernels computed directly from pre-origin state. No plan information.
    K=model.step(f['z'][:,1])[1][:,:,:8]
    b=combine(q['E'],K)
    d=combine(q['single_l1']-q['E'],K)
    return b,d
@t.no_grad()
def stats():
    start()
    for part in ['D','original','X']:
        x,_,_,truth=data(part);h=history(x)
        y=truth['y'].numpy().astype(float);n=len(y)//16
        preds={};scores=[];base=[];disp=[]
        for seed in SEEDS:
            f=inputs(part,seed)
            model=load(tr.Heads(),EQ/f'E_{seed}.pt')
            w,z,u=extract(f,model);q,p=route(w,z,strength(f),h,ck(seed))
            b,d=kernel_features(model,f,q,p)
            for k in ['E','single_l1','passive_only']:
                preds.setdefault(k,[]).append(ev.output(q[k],u))
            scores.append(p.numpy().ravel());base.append(b.numpy());disp.append(d.numpy())
        e={k:ev.errors(np.stack(b),y,n)[0].reshape(-1) for k,b in preds.items()}
        p=np.mean(scores,axis=0);v=np.repeat(np.array([a>0 for a,_,_,_ in pre.DESIGN]),n)
        b=np.mean(base,axis=0)[:,3:].mean(1);d=np.mean(disp,axis=0)[:,3:].mean(1)
        print(part,'bin/linear/feedback ~ n, total gain ×1000/N, b mean, delta, p')
        for name,feature,ends in [('step',b,[0,.35,.45,.55,.65,.75,.85,1,10]),('change',d,[-10,-.1,-.05,-.025,0,.025,.05,.1,10])]:
            for lo,hi in zip(ends,ends[1:]):
                vals=[]
                for m in [~v,v]:
                    j=m&(feature>=lo)&(feature<hi)
                    vals.append([j.sum(),*[round(1000*(e['E']-e[k])[j].sum()/m.sum(),3) for k in list(e)[1:]],*[round(float(a[j].mean()),2) for a in [b,d,p]]])
                print(name,lo,*vals,flush=True)
if __name__=='__main__':stats()
