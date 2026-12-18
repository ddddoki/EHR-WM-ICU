"""Development only after main analysis. Test outcomes used for subgroup diagnosis, no fitting here."""
from score import *
from route import proxy
@t.no_grad()
def analyze():
    start()
    for part in ['fit','choose']:
        f=inputs(part,1203)
        label=proxy(f).flatten().numpy()
        sub=label.reshape(16,-1)
        print(part,'proxy',sub[:8].mean(),sub[8:].mean(),flush=True)
    for part in ['D','original','X']:
        x,_,_,truth=data(part)
        h=history(x);y=truth['y'].numpy().astype(float)
        n=len(y)//16
        preds={};scores=[];weights=[]
        for seed in SEEDS:
            f=inputs(part,seed)
            model=load(tr.Heads(),EQ/f'E_{seed}.pt')
            w,z,u=extract(f,model)
            q,p=route(w,z,strength(f),h,ck(seed))
            for k in ['E','single_l1','active_only','passive_only']:
                preds.setdefault(k,[]).append(ev.output(q[k],u))
            scores.append(p.numpy().ravel())
        e={k:ev.errors(np.stack(b),y,n)[0].reshape(-1) for k,b in preds.items()}
        p=np.mean(scores,axis=0);v=np.repeat(np.array([a>0 for a,_,_,_ in pre.DESIGN]),n)
        print(part,'bin/linear/feedback ~ n, mean gain ×1000 (single_l1,active_only,passive_only)')
        for lo,hi in zip([0,.1,.3,.45,.55,.7,.9],[.1,.3,.45,.55,.7,.9,1]):
            vals=[]
            for m in [~v,v]:
                j=m&(p>=lo)&(p<hi)
                vals.append([j.sum(),*[round(1000*(e['E']-e[k])[j].mean(),2) for k in list(e)[1:]]])
            print(lo,*vals,flush=True)
if __name__=='__main__':analyze()
