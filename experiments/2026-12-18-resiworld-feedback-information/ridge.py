"""Regularization sensitivity on the same held-out proxy scale."""
from probe import *
from score import Panel,ci,write
@t.no_grad()
def fitseed(seed):
    E=np.load(cg.PRE/'events.npz')
    part=E['part'];pid=E['pid']
    x=T(E['x']);a=T(E['a']);p=T(np.load(cg.PRE/f'cache{seed}.npz')['p'])
    ll=T(np.load(cg.OLD/'private/evidence.npz')['full'])
    d=batchdata(seed,x,a,p,ll)
    y=T(E['y']);A=targets(x,a,y,d);X=features(x,d,p,ll)
    good=arr(A['valid']&y[:,3:].isfinite().any(1))
    fit,va,ho=[idx(s) for s in (good&(part==0),good&(part==1),good&(part==2)&(arr(x[:,-1,8])==0))]
    assert (len(fit),len(ho))==(38392,20411)
    Y=t.stack([A['proxy'],A['fixed']],1).double()
    w=wc(pid[arr(fit)])[:,None].double();wm=wc(pid[arr(va)])[:,None].double()
    center=(Y[fit]*w).mean(0)
    out=dict(truth=arr(Y[ho]),mean=np.broadcast_to(arr(center),(len(ho),2)))
    chosen={}
    for k,h in X.items():
        v=Z(h,norm(h[fit])).double()
        u=v-(v[fit]*w).mean(0)
        c=(u[fit].T*w.T)/len(fit)
        cov=c@u[fit];cross=c@(Y[fit]-center)
        wd=T([.001,.01,.1,1.,10.,100.]).double()
        b=t.linalg.solve(cov[None]+wd[:,None,None]*t.eye(v.size(1),device='cuda'),cross[None])
        pred=(center+u[va]@b).clamp(0,1)
        val=((pred-Y[va]).square()*wm[None]).mean(1)
        ix=val.argmin(0)
        coef=t.stack([b[ix[j],:,j] for j in range(2)],1)
        chosen[k]=[round(float(x),4) for x in wd[ix]]
        out[k]=arr((center+u[ho]@coef).clamp(0,1))
    return out,chosen,pid[arr(ho)]
if __name__=='__main__':
    ps=[];cfg=[]
    for seed in SEEDS:
        o,x,pid=fitseed(seed);ps.append(o);cfg.append(x)
    (OUTD/'ridge.json').write_text(json.dumps(cfg,indent=2)+'\n')
    pred={k:np.mean([s[k] for s in ps],0) for k in ps[0]}
    y=pred.pop('truth')
    mask=np.ones(len(pid),bool)
    panel=Panel(pid,pid,mask)
    rows=[]
    for j,label in enumerate(['proxy','fixed']):
        e=panel.avg([(q[:,j]-y[:,j])**2 for q in pred.values()]).T
        for k,row in zip(pred,e):
            scale=ci((e[list(pred).index('both4')]-row)/e[0])
            rows.append(dict(**panel.meta,target=label,model=k,**ci(1-row/e[0]),
                vs_both4=scale['estimate'],vs_lo95=scale['lo95'],vs_hi95=scale['hi95']))
            log(label,k,rows[-1]['estimate'])
    write('ridge',rows)
