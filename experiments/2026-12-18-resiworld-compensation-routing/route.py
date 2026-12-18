"""Single-outcome supervision. Neither simulator labels nor potential outcomes enter fitting."""
from panels import (P,HERE,OUT,LAST,SEEDS,tr,EQ,load,t,np,make,Residual,strength,
                    combine,checked,extract,inputs,start,history,data)
from torch import nn
import copy,time,json
def passive():
    # Broad two-filter null, analytic step responses. One unit of negative pressure change is not assumed.
    a=t.tensor([3,5,8,12,18,26,38,55,80,115,165,240],dtype=t.float64)
    i,j=t.triu_indices(len(a),len(a))
    r=a[i,None];tau=a[j,None];x=t.arange(1,17,dtype=t.float64)[None]*30
    s=1-(tau*(-x/tau).exp()-r*(-x/r).exp())/t.where(tau==r,1.,tau-r)
    return t.where(tau==r,1-(1+x/tau)*(-x/tau).exp(),s).float()
def proxy(f):
    # Exactly one factual response for each training/selection history.
    y=f['y'];a=f['future']
    assert y.ndim==2 and y.shape[1]==8 and a.shape[1:]==(8,16)
    u=a@passive().T
    scale=(u*y[:,:,None]).sum(1).clamp_min(0)/u.square().sum(1).clamp_min(1e-8)
    err=(y[:,:,None]-scale[:,None]*u).norm(dim=1).amin(1)/(y.norm(dim=1)+.02)
    # Tolerate interpolation error and saturate on clearly incompatible fits.
    return ((err-.02)/.14).clamp(0,1)[:,None]
def signals(h):
    y,d,sd=h
    n=y.size(0);index=t.arange(8)
    lag=index[:,None]-index
    x=d[:,lag.clamp_min(0)]*(lag>=0)
    # Dose return anchor estimated from the observed action, never from a group index.
    mask=(d>1.e-6).float().cumsum(1).clamp_max(1)
    L=mask.sum(1,keepdim=True).clamp_min(1);v=sd[:,None]
    r=(y/v).clamp(-8,8);after=r*mask
    age=mask.cumsum(1)-(L+1)/2
    extra=[after.sum(1,True)/L.sqrt(),(after*age).sum(1,True)/(age*mask).norm(dim=1,keepdim=True).clamp_min(1),
           after.relu().sum(1,True)/L.sqrt(),after.amax(1,True),r.amin(1,True),L/6,v]
    resp=x@passive()[:,:8].T
    # Goodness of passive fits and post-restoration residual, averaged over templates.
    loss=[]
    for scale in [.7,1.,1.3]:
        e=(y[:,:,None]-resp*scale)/v[:,:,None]
        l=-.5*e.square().sum(1)
        loss.extend([l.logsumexp(1,True),(((e*mask[:,:,None]).sum(1)/L.sqrt())*l.softmax(1)).sum(1,True)])
    return t.cat([d,r,y,*extra,*loss],1)
def norm(x):return x.mean(0),x.std(0).clamp_min(.05)
def Z(x,st):return ((x-st[0])/st[1]).clamp(-6,6)
def network(d):return nn.Sequential(nn.Linear(d,24),nn.SiLU(),nn.Linear(24,1))
def fit(seed,net,fun,dev,val,lr=.0015):
    opt=t.optim.AdamW(net.parameters(),lr=lr,weight_decay=.001)
    rng=t.Generator().manual_seed(seed)
    curve=[];best=float('inf')
    for epoch in range(25):
        if epoch>0:
            if epoch==18:opt.param_groups[0]['lr']*=.25
            for idx in t.randperm(len(dev[0]),generator=rng).split(320):
                opt.zero_grad(set_to_none=True);err=fun(net,*[a[idx] for a in dev])
                err.backward();t.nn.utils.clip_grad_norm_(net.parameters(),1.);opt.step()
        with t.no_grad():score=fun(net,*val).item()
        assert np.isfinite(score)
        curve.append(score)
        if score<best:state=copy.deepcopy(net.state_dict());best=score;be=epoch
    net.load_state_dict(state);net.eval()
    return state,dict(epoch=be,curve=curve,parameters=sum(p.numel() for p in net.parameters()))
def coeff(p):
    return ((.5-p)*4).clamp(0,1),((p-.5)*4).clamp(0,1)
def single_gate(seed,d):
    # The old file also contains other controls. Only load its single factual L1 state.
    m=Residual(d,'projected')
    m.load_state_dict(t.load(LAST/'private'/f'ctrl{seed}.pt',map_location='cpu',weights_only=True)['single_l1'])
    return m.eval()
def train():
    start();tic=time.time()
    parts=('fit','choose')
    raw=[data(k) for k in parts]
    labels=[proxy(z[-1]) for z in raw]
    features=[signals(history(z[0])) for z in raw]
    ns=norm(features[0])
    ds=[(Z(x,ns),y) for x,y in zip(features,labels)]
    prior=labels[0].mean().item()
    assert .15<prior<.85
    print('training proxy mean',prior,flush=True)
    def bce(m,x,y):
        z=m(x)
        return .5*(y*nn.functional.softplus(-z)/prior+(1-y)*nn.functional.softplus(z)/(1-prior)).mean()
    def loss(m,w,r,x,u,y,c):
        return ((combine(m(w,r,x),u)-y).abs().mean(1,True)*c).mean()/c.mean().clamp_min(1e-6)
    for seed in SEEDS:
        t.manual_seed(seed);gate=network(ds[0][0].shape[1])
        save={'stats':ns};info={'seed':seed,'proxy_mean':[float(d.mean()) for d in labels],
          'hash':{p.name:tr.sha(p) for p in [HERE/'PROTOCOL.md',HERE/'route.py',HERE/'panels.py',
          LAST/'learn.py',LAST/'private'/f'ctrl{seed}.pt',EQ/f'E_{seed}.pt']}}
        save['gate'],info['gate']=fit(seed,gate,bce,*ds,lr=.003)
        with t.no_grad():
            p=gate(ds[1][0]).sigmoid()
            s,a=coeff(p);save['coef']=t.tensor([s.mean(),a.mean()])
            info['val_coef']=save['coef'].tolist()
        head=load(tr.Heads(),EQ/f'E_{seed}.pt')
        dev,nm=make(seed,'fit',head);val,_=make(seed,'choose',head,nm)
        save['norm']=nm
        for k in ['passive','active','replica']:
            t.manual_seed(seed)
            m=Residual(dev[2].size(1),'projected')
            def block(b,h):
                v={'passive':1-h,'active':h,'replica':t.ones_like(h)}[k]
                return b[:3]+b[5:]+(v,)
            st,info[k]=fit(seed,m,loss,block(dev,labels[0]),block(val,labels[1]))
            if k=='replica':
                old=single_gate(seed,dev[2].size(1))
                with t.no_grad():
                    err=float((m(*val[:3])-old(*val[:3])).abs().max())
                    info['replication_delta']=err
                    print(seed,'replication max abs',err,flush=True)
                    assert err<.0001
            save[k]=st
        t.save(save,P/f'routing{seed}.pt')
        (OUT/f'train{seed}.json').write_text(json.dumps(info,indent=2)+'\n')
        print(seed,info['val_coef'],[info[k]['epoch'] for k in ['gate','passive','active','replica']],round(time.time()-tic,1),flush=True)
@t.no_grad()
def route(w,x,r,h,ck):
    x=Z(x,ck['norm']);g=Z(signals(h),ck['stats'])
    gate=network(g.size(1));gate.load_state_dict(ck['gate']);gate.eval()
    p=gate(g).sigmoid()
    q0=w.exp()
    def expert(k):
        net=Residual(x.size(1),'projected')
        net.load_state_dict(ck[k]);net.eval()
        return net(w,r,x)
    low,high,old=[expert(k) for k in ('passive','active','replica')]
    u,v=coeff(p);s,a=ck['coef']
    def mix(c,d):return (1-c-d)*q0+c*low+d*high
    result={'E':q0,'single_l1':old,'aware':mix(u,v),'soft':(1-p)*low+p*high,
            'protect':mix(0.,v),'constant':mix(s,a),'gated_l1':(1-v)*q0+v*old,
            'shrink_l1':(1-a)*q0+a*old,'passive_only':low,'active_only':high}
    for k,q in result.items():
        checked(q)
        if not r.any():t.testing.assert_close(q,q0,rtol=0,atol=2e-7);result[k]=q0
    return result,p
if __name__=='__main__':train()
