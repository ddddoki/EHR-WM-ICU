"""Shared-trajectory bridge. No EHR files, no patient-derived inputs."""
from pathlib import Path
import os,sys,time,csv,json,copy,importlib.util,math,itertools
import numpy as np
import torch as t
H=Path(__file__).resolve().parent
B=next(p for p in H.parents if (p/'csd_full_revision_20261205').is_dir())
sys.path[:0]=[str(B/x) for x in ('csd_full_revision_20261205','csd_m1_gru96_four_groups_20261203','csd_m2_fourpath_pilot_20261204','resiworld_compensation_20261217')]
import net
from resilience import sim,par,plans
bl=next(B.glob('csd_stage1_external_baselines_20261204/run.py'),B/'csd_baselines_3AkV8qXz/run.py')
spec=importlib.util.spec_from_file_location('baselines',bl);baseline=importlib.util.module_from_spec(spec);spec.loader.exec_module(baseline)
seed=int(sys.argv[1]);quick='--smoke' in sys.argv
dev='cpu' if quick or not t.cuda.is_available() else 'cuda'
t.set_num_threads(2);t.manual_seed(seed);t.backends.cuda.matmul.allow_tf32=True
tic=time.time()
def log(*a):print(round(time.time()-tic,2),*a,flush=True)
def tensor(x):return t.as_tensor(x,dtype=t.float32,device=dev)
with open(H/'cells.csv') as f:cases=[(int(a),int(b),float(c),float(d),float(e),0) for a,b,c,d,e in list(csv.reader(f))[1:]]
assert len(cases)==15
cases.extend([(2,30,.35,.05,1,0),(2,30,.35,.6,0,0),(2,30,.35,.6,1,0),(1,30,.15,.6,.2,4),(2,30,.15,.2,.2,4)])
U=plans.copy()
for j in [30,60,90,120,150,180]:
    for v in [.20,.40,.60,.80,1.]:
        if v<1:U.append({0:-v,j:v-1})
        U.append({0:-v,j:v*.5})
        U.append({0:-v,j:v})
actions=np.array([[1+sum(z for j,z in u.items() if j<=i*30) for i in range(8)] for u in U])
assert np.linalg.norm(actions[:3,None]-actions[None,3:],axis=2).min()>.001
def build(cv,k):
    if k==0:
        s,g,m=np.array(list(itertools.product([.75,1,1.25],[-2,-1,0,1,2],[0,1]))).T
        r=np.where(m,90,15)*s; tau=np.where(m,15,90)*s;g=1+cv*g/np.sqrt(2)
        def response(u):
            x=d=0
            for j,v in u.items():
                dt=np.maximum(np.arange(15,241,15)[None]-j,0)
                a=r[:,None];b=tau[:,None];ea=np.exp(-dt/a);eb=np.exp(-dt/b)
                x=x+v*g[:,None]*(1-(a*ea-b*eb)/(a-b));d=d+v*(1-ea)
            return np.stack([x,d],1)
    else:
        P=par(cv)
        def response(u):return sim(P,u,step=1)[:,[1,0],2::3]
    sign=1 if not k else -1
    hist=np.stack([response({0:sign,j:-sign}) for j in (30,60)],1)
    target=np.stack([response(u)[:,0,1::2] for u in U],1)
    return hist,target
banks={key:build(*key) for key in set((v[2],v[5]) for v in cases)}
def draw(j,n,rs,test=False):
    h,dt,cv,sd,A,k=cases[j];rng=np.random.default_rng(rs)
    hist,F=banks[cv,k];idx=rng.integers(len(F),size=n)
    valid=np.arange(15,241,15)%dt==0
    clean=hist[:,:h].copy();clean[:,:,1]*=A
    clean*=valid
    obs=clean[idx]+rng.standard_normal((n,h,2,16))*sd*valid
    x=np.zeros((n,16,34),'f')
    x[:,:,9]=1
    for b in range(h):
        s=slice(16-8*h+8*b,16-8*h+8*b+8)
        x[:,s,1]=obs[:,b,0,1::2];x[:,s,2]=obs[:,b,1,1::2]
        x[:,s,3]=obs[:,b,0,::2];x[:,s,4]=obs[:,b,1,::2]
        x[:,s,17]=x[:,s,19]=valid[1::2];x[:,s,20]=valid[::2]
        x[:,s,9]+=(-1 if k else 1)*(np.arange(8)<=b)
    x[:,:,24:30]=[h/2,dt/60,cv,sd,A,k/4]
    if not test:
        a=rng.integers(3,len(U),size=n)
        return x,actions[a],F[idx,a]
    c=clean.reshape(len(F),-1);ll=(obs.reshape(n,-1)@c.T-.5*(c*c).sum(1))/sd**2
    post=np.exp(ll-ll.max(1,keepdims=True));post/=post.sum(1,keepdims=True)
    truth=F[idx,:3];pop=np.broadcast_to(F[:,:3].mean(0),truth.shape).copy()
    ideal=(post@F[:,:3].reshape(len(F),-1)).reshape(truth.shape)
    return tensor(x),truth,pop,ideal
def pair(a):
    return tensor(np.stack([a,a*0],-1))
def draw_all(n,rs):
    x,a,y=[np.concatenate(v) for v in zip(*(draw(j,n,rs+j) for j in range(len(cases))))]
    return tensor(x),pair(a),tensor(y)
train=draw_all(4 if quick else 320,37100);val=draw_all(2 if quick else 64,38100)
def direct(m,x,a):
    w,mu,var=m(x,a)
    return (w.exp()[:,:,None]*mu[:,:,1]).sum(1),w,mu[:,:,1],var[:,:,1]
def output(k,m,x,a,s=None):
    if k=='gru':return m(x,a)[:,:,1,1],None,None,None
    if k=='single':return direct(m,x,a)
    if s is None:s=m.m1.states(x)
    if k=='uniform':alpha=x.new_full((len(x),4),-math.log(4))
    else:alpha=m.evidence(x,s)[0]
    w,mu,var=m.forecast(x,a,s,alpha)
    return (w.exp()[:,:,None]*mu[:,:,1]).sum(1),w,mu[:,:,1],var[:,:,1]
def fit(k,m,epochs,lr):
    t.manual_seed(seed);rng=t.Generator().manual_seed(seed)
    opt=t.optim.AdamW([p for p in m.parameters() if p.requires_grad],lr=lr,weight_decay=.001)
    best=np.inf;curves=[]
    stages=k in ('uniform','replay')
    def cache(dat):
        if not stages:return dat
        with t.no_grad():s=t.cat([m.m1.states(x) for x in dat[0].split(256)])
        return (*dat,s)
    tr=cache(train);va=cache(val)
    def get(d,i):
        x,a,y=[v[i] for v in d[:3]]
        v,w,mu,var=output(k,m,x,a,d[3][i] if stages else None)
        mse=(v-y).square().mean()
        if k=='gru':return mse,mse
        vv=var.clamp_min(.0001)
        nll=-t.logsumexp(w[:,:,None]-.5*((mu-y[:,None]).square()/vv+vv.log()),1).mean()
        return mse,mse+.015*nll
    for e in range(1 if quick else epochs):
        if e==int(epochs*.7):opt.param_groups[0]['lr']*=.25
        m.train()
        for i in t.randperm(len(tr[0]),generator=rng).split(256):
            opt.zero_grad();loss=get(tr,i)[1];loss.backward();t.nn.utils.clip_grad_norm_(m.parameters(),1.);opt.step()
        m.eval()
        with t.no_grad():v=sum(float(get(va,i)[0])*len(i) for i in t.arange(len(va[0])).split(256))/len(va[0])
        curves.append(v)
        if v<best:best=v;ep=e+1;state=copy.deepcopy(m.state_dict())
        if e in (0,7,15,epochs-1):log(k,e+1,v)
    m.load_state_dict(state);m.eval();return dict(epoch=ep,validation=curves)
log('start',seed,dev,net.__file__,bl)
gru=baseline.GRU().to(dev);rw=net.Paths().to(dev)
meta={'gru':fit('gru',gru,40,.001),'single':fit('single',rw.m1,24,.00025)}
rw.m1.requires_grad_(False)
uniform=copy.deepcopy(rw)
meta['uniform']=fit('uniform',uniform,16,.002)
meta['replay']=fit('replay',rw,16,.002)
for key,m in [('uniform',uniform),('replay',rw)]:
    meta[key]['gates']=m.correction.detach().tanh()[:,1].tolist()
out={};N=10 if quick else 2048
with t.no_grad():
    for j in range(len(cases)):
        x,y,pop,ideal=draw(j,N,39100+j,True)
        out[j,'truth']=y;out[j,'population']=pop;out[j,'oracle']=ideal
        for name,m in [('gru',gru),('single',rw.m1),('uniform',uniform),('replay',rw)]:
            tmp=[]
            for b in x.split(256):
                a=pair(actions[:3]).repeat(len(b),1,1)
                xb=b.repeat_interleave(3,dim=0)
                if name in ('replay','uniform'):
                    s=m.m1.states(b)
                    al=m.evidence(b,s)[0] if name=='replay' else b.new_full((len(b),4),-math.log(4))
                    w,mu,_=m.forecast(xb,a,s.repeat_interleave(3,0),al.repeat_interleave(3,0))
                    v=(w.exp()[:,:,None]*mu[:,:,1]).sum(1)
                else:v=output(name,m,xb,a)[0]
                tmp.append(v.view(-1,3,8).cpu().numpy())
            out[j,name]=np.concatenate(tmp)
log('completed',seed)
if not quick:
    arrays={k:np.stack([out[j,k] for j in range(len(cases))]).astype('f') for k in ('truth','population','oracle','gru','single','uniform','replay')}
    assert all(np.isfinite(x).all() for x in arrays.values())
    np.savez_compressed(H/f'pred{seed}.npz',**arrays)
    (H/f'fit{seed}.json').write_text(json.dumps(dict(seed=seed,models=meta,cases=cases,N=N),allow_nan=False))
