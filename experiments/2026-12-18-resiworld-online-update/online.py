"""Conditional MAP forecast update at one hour. No outcome labels in the updater."""
import os,sys,time,json,hashlib,copy
from pathlib import Path
import numpy as np
import torch as t
from torch import nn
from device import choose
os.umask(0o077)
t.set_num_threads(2);t.set_num_interop_threads(1)
t.backends.cuda.matmul.allow_tf32=False
D=Path(__file__).resolve().parent;P=D/'private';O=D/'results'
O.mkdir(exist_ok=True);P.mkdir(exist_ok=True)
R=Path(os.environ.get('RESIWORLD_ROOT',D.parent))
A=R/'resiworld_paths_20261218/clinical/private'
B=R/'resiworld_evidence_20261218/private'
EXT=R/'resiworld_p0_bridge_20261218/eicu/PRIVATE'
CHECK=R/'resiworld_signal_audit_20261218/private'
OLD=R/'resiworld_clinical_gate_20261218/private'
START=time.monotonic();SEEDS=[1203,1204,1205]
def log(*s):print(round(time.monotonic()-START,2),*s,flush=True)
def sha(z):return hashlib.sha256(z.read_bytes()).hexdigest()
def T(x):return t.as_tensor(x,dtype=t.float32,device=DEVICE)
def arr(x):return x.detach().cpu().numpy()
def idx(m):return t.as_tensor(np.flatnonzero(m),device=DEVICE)
def mix(w,p):return (p*w[:,:,None]).sum(1)
def read(seed,external):
    bl=np.load(P/f'base{seed}.npz')
    if external:
        c=np.load(P/'eicu_time.npz');ext=np.load(EXT/'inputs.npz')
        z=np.load(CHECK/f'ex{seed}.npz')
        assert z['digest'].item()==sha(EXT/'inputs.npz')
        w=T(z['weight']);paths=T(z['paths'])
        x=T(ext['x'][:,:,[1,9,10,11,12,17,18,19,33]]);a=T(ext['a'])
        refs=dict(gru=T(bl['egru']),ehr=T(bl['eehr']),rw=mix(w,paths))
        t.testing.assert_close(refs['rw'],T(z['full']),atol=1e-5,rtol=1e-5)
        return refs,x,a,w,paths,c,T(z['joint'])
    c=np.load(P/'timecheck.npz');ev=np.load(A/'events.npz')
    pred=np.load(B/f'pred{seed}.npz')
    w=T(pred['full_w']);paths=T(pred['full_mu'])
    x=T(ev['x']);a=T(ev['a'])
    refs=dict(gru=T(bl['gru']),ehr=T(bl['ehr']),rw=mix(w,paths))
    z=np.load(OLD/f'clinical{seed}.npz')
    t.testing.assert_close(refs['rw'][-23060:],T(z['full']),atol=2.e-5,rtol=1.e-5)
    return refs,x,a,w,paths,c,T(z['joint'])
def noise_scale(x):
    obs=(x[:,:,7]>0)&(x[:,:,5]>0)&(x[:,:,8]==0)
    stable=obs[:,1:]&obs[:,:-1]&(t.diff(x[:,:,1].clamp(0,15).log1p(),dim=1).abs()<1.e-5)
    dif=t.diff(x[:,:,0],dim=1).abs().masked_fill(~stable,t.nan)
    n=stable.sum(1,True)
    floor=6.841812/15
    local=(dif.nanmedian(1,True).values.nan_to_num(floor*.67449)/.67449).clamp(.2,1.6)
    return ((n*local.square()+4*floor**2)/(n+4)).sqrt().clamp(4/15,22/15)
def features(x,a,base,w,paths,c,minute=60):
    # The common innovation model sees only elapsed actions and available observations.
    values=T(c['map'+str(minute)])
    chart=T(c['chart'+str(minute)])
    mask=values.isfinite().float();count=mask.sum(1,True)
    assert (chart.isfinite()==values.isfinite()).all() and chart.nan_to_num().max()<=minute+.001
    u0=x[:,[-1],1].clamp(0,15).log1p()
    step=a[:,:,0].clamp(0,15).log1p()-u0
    k=minute//30
    h=x[:,[-1],0];noise=noise_scale(x)
    tick=(chart.nan_to_num()/30).clamp(0,2)
    b1=tick.clamp(0,1);b2=(tick-1).clamp(0,1)
    def interp(v):
        return (1-b1)*h+(b1-b2)*v[:,0:1]+b2*v[:,1:2]
    y0=interp(base);e=(values.nan_to_num()-y0)*mask
    ymean=e.sum(1,True)/count.clamp_min(1)
    # Using only the first k bins ensures no access to later doses in the state update.
    du=step[:,:2].clone();co=a[:,:2,1].clone()
    du[:,k:]=0;co[:,k:]=0
    act=t.cat([du,co,du.abs()],1)
    h2=x[:,-4:,0]
    f=t.cat([e,e.abs(),e/noise,mask,tick,values.nan_to_num(),mask*y0,
        ymean,noise,u0,h,h2.mean(1,True),h2.std(1,keepdim=True),x[:,[-1],6],x[:,[-1],8],
        act,(tick[:,1:]-tick[:,:1])*mask.prod(1,True),e[:,:1]*e[:,1:]],1)
    # Prescribed suffix enters future readout only. Exponential input with a 45 min scale.
    rate=t.zeros_like(u0);filtered=[]
    for j in range(8):
        rate=.51341712*rate+.48658288*step[:,j:j+1]
        filtered.append(rate)
    q=t.cat(filtered,1)
    # Future response to the specified dose relative to current filtered input.
    drive=q[:,3:]-q[:,[k-1]]
    innovation=paths[:,:,:2]-base[:,None,:2]
    if k==1:innovation[:,:,1]=0
    shift=innovation[:,:,:1]*(b1-b2)[:,None]+innovation[:,:,1:2]*b2[:,None]
    assert t.isfinite(f).all() and t.isfinite(paths).all()
    return dict(f=f,mask=mask,obs=(count>0).float(),e=e,avg=ymean,n=count.clamp_min(1),sig=noise,
        drive=drive,base=base[:,3:],w=w,paths=paths[:,:,3:],shift=shift)
def take(v,i):return {k:x[i] for k,x in v.items()}
class Adapter(nn.Module):
    def __init__(self,d):
        super().__init__()
        self.net=nn.Sequential(nn.Linear(d,32),nn.SiLU(),nn.Linear(32,13))
        nn.init.zeros_(self.net[-1].weight);nn.init.zeros_(self.net[-1].bias)
    def forward(self,z,kind,remove=False,extra=False):
        g=self.net(z['f'])
        # Signed update, learned reliability by reading and forecast horizon.
        gain=.3+.65*g[:,:10].reshape(-1,2,5).tanh()
        level=(gain*z['e'][:,:,None]).sum(1)/z['n']
        new_gain=.24*g[:,10:11].tanh()*z['obs']
        delta=new_gain*z['drive'] if kind!='level' else 0.
        pred=z['base']+level+delta
        if kind!='online':return pred
        # Multiplicative posterior over coherent paths, centered around the common level innovation.
        center=(.3+.5*g[:,11:12].tanh())*z['avg']
        err=(z['e']-center)[:,None]
        temp=(g[:,12:13]-1.5).sigmoid()
        score=(z['mask'][:,None]*(2*err-z['shift'])*z['shift']).sum(2)
        ll=(.5*temp*score/z['sig'].square()).clamp(-6.,6.)
        un=z['w']*ll.exp()
        post=un/un.sum(1,True).clamp_min(1.e-9)
        post=t.where(z['obs']>0,post,z['w'])
        dx=mix(post-z['w'],z['paths'])
        if extra:return t.cat([.5*(post-z['w']).abs().sum(1,True),dx.abs().mean(1,True)*15,
            (new_gain*z['drive']).abs().mean(1,True)*15,level.abs().mean(1,True)*15],1)
        return pred if remove else pred+dx
def weight(p):
    _,i,n=np.unique(p,return_inverse=True,return_counts=True)
    return T(len(p)/len(n)/n[i])
def train(seed,kind,z,train,val,pid,target):
    t.manual_seed(seed)
    a=z['f'][train]
    mean=a.mean(0);scale=a.std(0).clamp_min(.04)
    d=dict(z,f=((z['f']-mean)/scale).clamp(-5,5))
    m=Adapter(a.size(1)).to(DEVICE)
    opt=t.optim.AdamW(m.parameters(),lr=.004,weight_decay=.01)
    pw=t.zeros(len(pid),device=DEVICE)
    for i in (train,val):pw[i]=weight(pid[arr(i)])
    v=target[:,3:]
    mask=v.isfinite().float();mask/=mask.sum(1,True).clamp_min(1)
    vv=v.nan_to_num()
    def loss(ii,fit=False):
        a=m(take(d,ii),kind)-vv[ii]
        y=(a.square()+.035**2).sqrt() if fit else a.abs()
        return (pw[ii]*(y*mask[ii]).sum(1)).mean()
    best=np.inf;trace=[]
    for ep in range(21):
        if ep:
            if ep==15:opt.param_groups[0]['lr']*=.25
            ix=train[t.as_tensor(np.random.default_rng(seed*100+ep).permutation(len(train)),device=DEVICE)]
            for ii in ix.split(1024):
                obj=loss(ii,True)
                opt.zero_grad(set_to_none=True);obj.backward()
                nn.utils.clip_grad_norm_(m.parameters(),1,error_if_nonfinite=True);opt.step()
        with t.no_grad():s=float(15*loss(val))
        trace.append(s)
        if s<best:best=s;be=ep;state=copy.deepcopy(m.state_dict())
    assert np.isfinite(trace).all()
    log(seed,kind,'epoch',be,round(best,5))
    return {'epoch':be,'curve':trace},dict(params=state,loc=mean,scale=scale,kind=kind)
@t.no_grad()
def apply(state,z,extra=False,remove=False):
    f=((z['f']-state['loc'])/state['scale']).clamp(-5,5)
    m=Adapter(f.size(1)).to(DEVICE)
    m.load_state_dict(state['params'])
    y=m(dict(z,f=f),state['kind'],remove,extra)
    assert t.isfinite(y).all()
    if not extra:assert t.equal(y[z['obs'][:,0]==0],z['base'][z['obs'][:,0]==0])
    return y
def work(seed):
    ev=np.load(A/'events.npz');part=ev['part'];pid=ev['pid']
    refs,x,a,w,p,c,joint=read(seed,False)
    Y=ev['y']
    assert c['check'].item()==hashlib.sha256(np.column_stack([pid,np.nan_to_num(Y)*1000]).round().astype('<i8').tobytes()).hexdigest()
    live=np.isfinite(c['map60']).any(1)
    ok=(ev['x'][:,-1,8]==0)&np.isfinite(Y[:,3:]).any(1)
    sel=ok&live&c['aligned60']
    fit,va,ho=[idx(m) for m in (sel&(part==0),sel&(part==1),part==2)]
    assert (len(fit),len(va),sum(sel&(part==2)))==(17469,313,8956)
    assert not np.intersect1d(pid[arr(fit)],pid[arr(va)]).size
    target=T(Y[:int((part<2).sum())])
    cfg={};states={}
    for model,base in refs.items():
        z=features(x,a,base,w,p,c)
        for kind in (['adapt','level','online'] if model=='rw' else ['adapt','level']):
            key=model+'_'+kind
            cfg[key],states[key]=train(seed,kind,z,fit,va,pid,target)
    t.save(states,P/f'online{seed}.pt')
    log(seed,'locked')
    for lab in ['mimic','eicu']:
        if lab=='eicu':
            refs,x,a,w,p,c,joint=read(seed,True)
            ho=t.arange(len(x),device=DEVICE)
        out={'prior_gate':arr(joint[:,3:])}
        for model,base in refs.items():
            z=take(features(x,a,base,w,p,c),ho)
            out[model]=arr(z['base'])
            out[model+'_simple']=arr(z['base']+.3*z['avg'])
            for k,state in states.items():
                if k.startswith(model+'_'):out[k]=arr(apply(state,z))
            if model=='rw':
                out['same_no_path']=arr(apply(states['rw_online'],z,remove=True))
                out['diagnostic']=arr(apply(states['rw_online'],z,extra=True))
                z30=take(features(x,a,base,w,p,c,minute=30),ho)
                out['rw_30']=arr(apply(states['rw_online'],z30))
                # Swapping late schedules cannot change any inputs to the update.
                test=a.clone();test[:,2:]=.25
                zp=take(features(x,test,base,w,p,c),ho)
                for f in ['f','shift','e','mask']:assert t.equal(z[f],zp[f])
        m=T(c['map60'])[ho]
        out['carry']=arr(t.where(m[:,1:].isfinite(),m[:,1:],m[:,:1]).expand(-1,5))
        assert all(np.isfinite(v).all() for k,v in out.items() if k!='carry')
        np.savez_compressed(P/f'{lab}{seed}.npz',**out)
    cfg.update(seed=seed,train=len(fit),selection=len(va),device=DEVICE,
        sha={f.name:sha(f) for f in [D/'online.py',D/'PROTOCOL.md',P/'timecheck.npz',P/'eicu_time.npz']})
    (O/f'clinical{seed}.json').write_text(json.dumps(cfg,indent=2)+'\n')
    log(seed,'completed')
if __name__=='__main__':
    for seed in SEEDS:
        DEVICE=choose();log('start',seed,DEVICE);work(seed)
