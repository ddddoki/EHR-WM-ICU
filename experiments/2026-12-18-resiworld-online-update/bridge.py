"""Assess feedback information retained by the actual frozen clinical update."""
import online as m
from online import t,np,nn,P,O,A,B,arr,T,SEEDS,log,choose
import csv
def simulate(u,p,dt):
    rho,tau,g,k,d=p.T
    drug=t.zeros_like(k);y=t.zeros_like(k);c=t.zeros_like(k)
    ylist=[y]
    def f(a,b,v):return (current-a)/rho,(g*a-b+v)/tau,(k*(-b).relu()-v)/d
    for minute in range(60):
        current=u[:,minute//30]
        for _ in range(int(1/dt)):
            a,b,v=f(drug,y,c)
            a2,b2,v2=f(drug+dt*a/2,y+dt*b/2,c+dt*v/2)
            a3,b3,v3=f(drug+dt*a2/2,y+dt*b2/2,c+dt*v2/2)
            a4,b4,v4=f(drug+dt*a3,y+dt*b3,c+dt*v3)
            drug=drug+(dt/6)*(a+2*a2+2*a3+a4)
            y=y+(dt/6)*(b+2*b2+2*b3+b4)
            c=c+(dt/6)*(v+2*v2+2*v3+v4)
        ylist.append(y)
    return t.stack(ylist,1)
def ridge(z,cond,train,test):
    # Fit one decoder on individual rows. No twin differencing at test.
    n=int(train.sum())
    x=t.cat([cond,z,(z[:,:,None]*cond[:,None]).flatten(1)],1).double()
    a=x[train];loc=a.mean(0);sd=a.std(0).clamp_min(1.e-5)
    v=((x-loc)/sd).clamp(-8,8)
    M=v[train]
    label=(t.arange(n,device=z.device)%2).double()-.5
    beta=t.linalg.solve(M.T@M/n+.03*t.eye(M.size(1),device=z.device),M.T@label/n)
    return arr(v[test]@beta).reshape(-1,2)
def auc(y,pid):
    def cdf(a,b):
        q=np.sort(b)
        return (q.searchsorted(a,'left')+q.searchsorted(a,'right'))/(2*len(b))
    a,b=y.T
    u=1-cdf(a,b);v=cdf(b,a);est=u.mean()
    _,j=np.unique(pid,return_inverse=True)
    inf=np.bincount(j,weights=u+v-2*est)/len(u)
    return est,inf
def interval(v,d):
    r=1.96*np.linalg.norm(d)
    return v,v-r,v+r
@t.no_grad()
def read(z,state):
    net=m.Adapter(z['f'].size(1)).to(m.DEVICE);net.load_state_dict(state['params'])
    f=((z['f']-state['loc'])/state['scale']).clamp(-5,5)
    pred=net(dict(z,f=f),'online')
    g=net.net(f)
    center=(.3+.5*g[:,11:12].tanh())*z['avg']
    score=(z['mask'][:,None]*(2*(z['e']-center)[:,None]-z['shift'])*z['shift']).sum(2)
    ll=(.5*(g[:,12:13]-1.5).sigmoid()*score/z['sig'].square()).clamp(-6.,6.)
    a=z['w']*ll.exp()
    change=a/a.sum(1,True)-z['w']
    no=net(dict(z,f=f),'online',True)
    t.testing.assert_close(pred-no,m.mix(change,z['paths']),atol=3.e-6,rtol=1.e-5)
    return pred-z['base'],change
@t.no_grad()
def main():
    m.DEVICE=choose();log(m.DEVICE)
    c=np.load(P/'timecheck.npz');ev=np.load(A/'events.npz')
    part=ev['part'];ok=(part!=1)&(ev['x'][:,-1,8]==0)&np.isfinite(ev['y'][:,3:]).any(1)&c['aligned60']&np.isfinite(c['map60']).any(1)
    tr=np.repeat(part[ok]==0,2);te=~tr
    assert tr.sum()==2*17469 and te.sum()==2*8956
    pid=ev['pid'][ok][~tr[::2]]
    def dup(z):return T(z).repeat_interleave(2,dim=0)
    x=dup(ev['x'][ok]);a=dup(ev['a'][ok])
    hist=m.noise_scale(x)
    n=ok.sum()
    rng=np.random.default_rng(121889)
    r=np.array([[10,45],[45,10],[90,15],[15,90]])[rng.integers(4,size=n)]
    g=rng.choice([.65,.85,1.15,1.35],size=n);k=rng.choice([3.4,4.6],size=n);d=rng.choice([76.5,103.5],size=n)
    pp=dup(np.column_stack([r,g,k,d])).double();pp[::2,3]=0
    u=(a[:,:2,0].clamp(0,15).log1p()-x[:,[-1],1].clamp(0,15).log1p())*(5.207179/15.)
    traces=simulate(u.double(),pp,1.)
    diff=(traces[:512]-simulate(u[:512].double(),pp[:512],.5)).abs().max()
    assert diff<1.e-5
    eps=dup(rng.normal(size=(n,2)))
    cache=[]
    for seed in SEEDS:
        ck=t.load(P/f'online{seed}.pt',map_location=m.DEVICE,weights_only=True)
        f=np.load(B/f'pred{seed}.npz');pr=dup(f['full_mu'][ok]);w=dup(f['full_w'][ok])
        cache.append((w,pr,m.mix(w,pr),ck))
    rows=[]
    for dense in [False,True]:
        tick=dup(c['chart60'][ok])
        if dense:tick[:]=T([30,60])
        mask=tick.isfinite()
        tt=tick.nan_to_num().clamp(0,60)
        lo=tt.long();hi=(lo+1).clamp_max(60)
        y=traces.gather(1,lo)+(tt-lo)*(traces.gather(1,hi)-traces.gather(1,lo))
        gap=(y*mask).reshape(-1,2,2).diff(dim=1).norm(dim=2).flatten()
        for noise in [0.,1.]:
            target=(y.float()+x[:,[-1],0]+noise*eps*hist).masked_fill(~mask,t.nan)
            cond=t.cat([u,u.abs(),mask.float(),tt/60,hist,x[:,[-1],0],u[:,[1]]-u[:,[0]]],1)
            info=dict(chart60=tick,map60=target)
            logs=[]
            for w,pr,base,ck in cache:
                z=m.features(x,a,base,w,pr,info)
                dx,dw=read(z,ck['rw_online'])
                logs.append(dict(initial=w,innovation=z['e'],forecast_change=dx,weight_change=dw,
                    level_change=m.apply(ck['rw_level'],z)-z['base']))
            res={key:t.stack([v[key] for v in logs]).mean(0) for key in logs[0]}
            res['level_and_weights']=t.cat([res['level_change'],res['weight_change']],1)
            refs={key:auc(ridge(v,cond,tr,te),pid) for key,v in res.items()}
            assert abs(refs['initial'][0]-.5)<1.e-7
            oracle=(t.special.ndtr(gap/(2*hist[::2,0])) if noise else .5+.5*(gap>1.e-9).float())
            opt=float(oracle[te[::2].copy()].mean())
            for key,(v,inf) in refs.items():
                b,bi=refs['level_change']
                est,lo95,hi95=interval(v,inf)
                diff,l,h=interval(v-b,inf-bi)
                rows.append(dict(timing='both' if dense else 'recorded',noise=noise,signal=key,pairs=len(pid),
                    patients=len(np.unique(pid)),auc=est,lo95=lo95,hi95=hi95,vs_level=diff,delta_lo=l,delta_hi=h,
                    ideal_accuracy=opt))
            log(dense,noise,opt,{k:round(v[0],4) for k,v in refs.items()})
    with (O/'bridge.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n');w.writeheader();w.writerows(rows)
if __name__=='__main__':main()
