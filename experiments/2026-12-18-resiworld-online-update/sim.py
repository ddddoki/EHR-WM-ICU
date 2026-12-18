"""Simulator-only online updates. Mechanism labels supervise all three methods equally."""
import sys,os,csv,math,time,json,copy,hashlib
from pathlib import Path
from itertools import product
import numpy as np
import torch as t
from torch import nn
import torch.nn.functional as F

D=Path(__file__).resolve().parent
ROOT=Path(os.environ.get('RESIWORLD_ROOT',D.parent))
sys.path.insert(0,str(ROOT/'resiworld_paths_20261218'))
import scenarios as S
SEEDS=(1203,1204,1205)
KINDS=('four_path','gru','causal_transformer')
RGRID=((10,45),(15,90))
YGRID=((16,75),(23,88))
SMOKE='--smoke' in sys.argv
from device import choose
DEV='cpu' if '--cpu' in sys.argv else choose()
OUT=D/('private/smoke' if SMOKE else 'results')
T0=time.monotonic()
def log(*args):print(round(time.monotonic()-T0,2),*args,flush=True)
def vec(x):return t.as_tensor(x,dtype=t.float32,device=DEV)
def long(x):return t.as_tensor(x,dtype=t.long,device=DEV)

def bank(P,when,step=.5):
    # Include the direct branch by clamping its drug state to the dose at each step.
    rho,tau,g,b,delay=P[:,:5].T[...,None]
    def f(z,u):
        d,y,c=z
        return ((u-d)/np.maximum(1.,rho),(g*d-y+c)/tau,(b*np.maximum(-y,0.)-c)/delay)
    def shift(z,j,a):return tuple(x+a*v for x,v in zip(z,j))
    def run(z,u):
        z=(np.where(rho==0,u,z[0]),*z[1:])
        for _ in range(round(30/step)):
            j1=f(z,u);j2=f(shift(z,j1,step/2),u)
            j3=f(shift(z,j2,step/2),u);j4=f(shift(z,j3,step),u)
            z=tuple(x+step*(a+2*b+2*c+d)/6 for x,a,b,c,d in zip(z,j1,j2,j3,j4))
        return z
    act=np.ones(16);j=8 if when=='old' else 12;act[j:j+2]=0
    z=(np.zeros_like(g),)*3;h=[];v=[]
    for u in act:
        z=run(z,u-1);h.append(z[1].copy())
    for u in S.U.T:
        z=run(z,u[None]-1);v.append(z[1].copy())
    return np.concatenate([np.broadcast_to(np.stack(h,-1),(len(P),len(S.U),16)),np.stack(v,-1)],-1)

def build():
    # The learned estimator receives a fixed approximate dictionary only.
    C=np.array(list(product([0.,10.,45.,90.],[8.,20.,45.,90.],[.7,1.,1.3],[0.,3.],[90.])))
    Y=[];R=[];dic=[];acts=[]
    for when in ['old','recent']:
        a,h,v,p=S.bank(when)
        obs=np.concatenate([np.broadcast_to(h[:,None],(len(p),len(S.U),16)),v],-1)
        assert abs(obs-bank(p,when)).max()<1.e-5
        # Outcomes of swapped passive twins are mathematically identical.
        new=p.copy()
        for (r,s),(u,w) in zip(RGRID,YGRID):
            f=(p[:,0]==r)&(p[:,1]==s);rev=(p[:,0]==s)&(p[:,1]==r)
            assert f.sum()==rev.sum()==32
            new[f,:2]=u,w;new[rev,:2]=w,u
        for grid,res in ((obs,R),(bank(new,when,.25),Y)):
            block=grid.reshape(2,2,2,2,8,87,24)
            assert abs(block[0,:,:,0]-block[0,:,:,1]).max()<1.e-8
            block[0,:,:,1]=block[0,:,:,0]
            res.append(grid)
        acts.append(a)
        dic.append(bank(C,when).transpose(1,0,2))
    return np.array(acts),np.array(R),np.array(Y),vec(np.array(dic)),vec(C)

def data(meta,part):
    acts,reg,novel,_,_=meta
    n,key={'train':(6144,37152),'dev':(1024,37153),'R':(4096,37154),'Y':(4096,37155)}[part]
    if SMOKE:n=32
    rng=np.random.default_rng(key)
    # Groups of four share the same history, noise realization, plan and nuisance draws.
    # Only the feedback switch and the assignment of the time constants change.
    def rep(x):return np.repeat(x,4,axis=0)
    tem=rep(rng.integers(2,size=n))
    level=rep(rng.permutation(np.tile([.2,.6],n//2)))
    u=rep(rng.integers(3,len(S.U),size=n))
    j=rep(rng.integers(4,size=n)*16+rng.integers(8,size=n))
    b=np.tile([0,0,1,1],n);s=np.tile([0,1,0,1],n)
    clean=(novel if part=='Y' else reg)[tem,j+64*b+8*s,u]
    obs=clean[:,:18]+rep(rng.normal(size=(n,18)))*level[:,None]
    doses=np.concatenate([acts[tem],S.U[u]],1)
    x=np.zeros((4*n,24,5),'f')
    x[:,:,0]=doses-1.;x[:,:18,1]=obs;x[:,:18,2]=1.
    x[:,:,3]=level[:,None];x[:,:,4]=(np.arange(24)-15)/8.
    assert (x[0::4]==x[1::4]).all()
    return vec(x),long(tem),long(u),vec(clean[:,19:]),vec(np.stack([b,s],1))

class Paths(nn.Module):
    def __init__(self,meta):
        super().__init__()
        _,_,_,self.dic,p=meta
        self.cls=t.stack([(p[:,3]>0).float(),(p[:,0]>p[:,1]).float()],1)
        self.bias=nn.Parameter(t.randn(len(p),device=DEV)*.015)
        self.temperature=nn.Parameter(t.zeros(2))
        self.cal=nn.Linear(2,2)
        nn.init.eye_(self.cal.weight);nn.init.zeros_(self.cal.bias)
        self.delta=nn.Parameter(t.zeros(5))
    def forward(self,x,j,u,k):
        h=self.dic[j,u]
        e=x[:,None,:18,1]-h[:,:,:18]
        mask=(t.arange(18,device=x.device)[None,:]<16+k[:,None])
        sq=e.square()*mask[:,None]
        sd=x[:,0,3:4]
        alpha=(self.temperature[0]+self.temperature[1]*(sd-.4)).clamp(-2,2).exp()
        logits=self.bias[None]-.5*alpha*sq.sum(-1)/sd.square()
        w=logits.softmax(1)
        read=lambda z:t.bmm(w[:,None],z).squeeze(1)
        level=(read(e[:,:,16:])*mask[:,16:]).sum(1,keepdim=True)/k[:,None].clamp_min(1)
        pred=read(h[:,:,19:])+.5*self.delta.tanh()[None]*level
        # Posterior probability of feedback and of drug constant > patient constant.
        c=self.cal(t.logit((w@self.cls).clamp(1.e-5,1.-1.e-5)))
        return pred,c

class Seq(nn.Module):
    def __init__(self,kind):
        super().__init__();self.gru=kind=='gru'
        if self.gru:
            d=48;self.enc=nn.GRU(5,d,num_layers=2,batch_first=True)
        else:
            d=32;self.inp=nn.Linear(5,d)
            self.enc=nn.TransformerEncoder(nn.TransformerEncoderLayer(d,4,96,dropout=0.,batch_first=True,
                     activation='gelu'),2)
            self.pos=nn.Parameter(.05*t.randn(24,d))
            self.register_buffer('mask',t.ones(24,24,dtype=t.bool).triu(1))
        self.reg=nn.Sequential(nn.Linear(d,32),nn.SiLU(),nn.Linear(32,1))
        self.cls=nn.Sequential(nn.Linear(d,32),nn.SiLU(),nn.Linear(32,2))
    def forward(self,x,j,u,k):
        x=x.clone()
        x[:,:,1:3]*=(t.arange(24,device=x.device)[None,:]<16+k[:,None])[:,:,None]
        if self.gru:z=self.enc(x)[0]
        else:z=self.enc(self.inp(x)+self.pos[None],mask=self.mask)
        return self.reg(z[:,19:]).squeeze(2),self.cls(z[t.arange(len(x),device=x.device),15+k])

def objective(pred,c,y,target):
    return F.smooth_l1_loss(pred,y,beta=.08)+.15*F.binary_cross_entropy_with_logits(c,target)
@t.no_grad()
def evaluate(m,dt,check=False):
    m.eval();result=[];val=0
    for j in range(3):
        out=[]
        for i in t.arange(len(dt[0]),device=DEV).split(1024):
            x,l,u,y,g=[z[i] for z in dt];k=t.full_like(u,j)
            pred,c=m(x,l,u,k)
            if check and len(out)==0:
                v=x.clone();v[:,16+j:,1:3]=10.
                q,f=m(v,l,u,k)
                t.testing.assert_close(q,pred);t.testing.assert_close(f,c)
                # Later actions do not influence the mechanism posterior or prefix.
                a=S.U[u.cpu().numpy()]
                other=long([np.flatnonzero((S.U[:,:j]==r[:j]).all(1))[0] for r in a])
                v[:,:,0][:,16:]=vec(S.U[other.cpu().numpy()]-1)
                z,cc=m(v,l,other,k)
                t.testing.assert_close(cc,c,atol=2.e-5,rtol=2.e-5)
            val+=float(objective(pred,c,y,g))*len(i)/(3*len(dt[0]))
            out.append(t.cat([pred,c.sigmoid()],1))
        result.append(t.cat(out).cpu().numpy())
    return np.stack(result),val

def fit(meta,kind,train,dev,seed):
    t.manual_seed(seed);m=(Paths(meta) if kind=='four_path' else Seq(kind)).to(DEV)
    lr=.025 if kind=='four_path' else .002
    opt=t.optim.AdamW(m.parameters(),lr=lr,weight_decay=.002)
    rng=t.Generator(device=DEV).manual_seed(seed)
    best=np.inf;logdev=[]
    for ep in range(1 if SMOKE else 24):
        if ep in (15,21):opt.param_groups[0]['lr']*=.35
        m.train()
        for i in t.randperm(len(train[0]),generator=rng,device=DEV).split(768):
            x,l,u,y,g=[z[i] for z in train]
            k=t.randint(3,(len(x),),generator=rng,device=DEV)
            op=objective(*m(x,l,u,k),y,g)
            opt.zero_grad(set_to_none=True);op.backward()
            nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True);opt.step()
        _,v=evaluate(m,dev)
        logdev.append(v)
        if v<best:best=v;ix=ep+1;state=copy.deepcopy(m.state_dict())
    m.load_state_dict(state);log(kind,seed,ix,round(best,5))
    return m,dict(epoch=ix,validation=logdev,n=sum(p.numel() for p in m.parameters()))

def auc(x,tgt,sel):
    # Influence of one exchangeable quartet, including ties.
    n=len(x)//4;f=np.zeros_like(x,dtype=float)
    def cdf(x,y):
        y=np.sort(y);return (y.searchsorted(x,'left')+y.searchsorted(x,'right'))/(2*len(y))
    neg=sel&(tgt==0);pos=sel&(tgt==1)
    assert pos.sum()==neg.sum()>0
    v=1-cdf(x[neg],x[pos]);u=cdf(x[pos],x[neg]);r=u.mean()
    f[neg]=v-r;f[pos]=u-r
    return r,f.reshape(n,4).sum(1)*(n/len(u))

def score(pred,y,g):
    allrows=np.ones(len(y),bool)
    def meanerr(sel):
        a=abs(pred[:,:5]-y).mean(1)
        r=float(a[sel].mean())
        return r,((a-r)*sel).reshape(-1,4).sum(1)/(sel.mean()*4)
    p=g[:,0]==0
    metrics={'mae':meanerr(allrows),'mae_feedback':meanerr(~p),'mae_passive':meanerr(p),
        'feedback_auc':auc(pred[:,5],g[:,0],allrows),
        'order_auc_passive':auc(pred[:,6],g[:,1],p),'order_auc_feedback':auc(pred[:,6],g[:,1],~p)}
    assert abs(metrics['order_auc_passive'][0]-.5)<1.e-5
    return metrics

def ci(mid,f):
    half=1.96*np.std(f.astype(float),ddof=1)/np.sqrt(len(f))
    return dict(estimate=mid,lo95=mid-half,hi95=mid+half)
def summarize(panel,dt,z):
    y=dt[3].cpu().numpy().astype(float);g=dt[4].cpu().numpy()
    sd=dt[0][:,0,3].cpu().numpy()
    summary=[];pairs=[]
    for noise,sel in [('all',sd>0),('low',sd<.4),('high',sd>.4)]:
        h={'panel':panel,'noise':noise,'families':int(sel.sum()//4),'events':int(sel.sum())}
        allm={}
        for key in KINDS:
            v=np.array(z[key])[:,:,sel].astype(float)
            for i in range(3):
                ms=[score(w,y[sel],g[sel]) for w in [v[:,i].mean(0),*v[:,i]]]
                for metric,(mid,f) in ms[0].items():
                    info={f'seed{s}':ms[j+1][metric][0] for j,s in enumerate(SEEDS)}
                    allm[key,i,metric]=(mid,f,info)
                    summary.append(dict(**h,model=key,minutes=30*i,metric=metric,**ci(mid,f),**info))
        for (key,j,metric),(mid,f,info) in allm.items():
            # Both paired computation over time and equal-information comparisons.
            refs=[(key,0)] if j else []
            if j==2:refs.append((key,1))
            if key=='four_path':refs.extend([(a,j) for a in KINDS[1:]])
            for rk,i in refs:
                ref,e,se=allm[rk,i,metric]
                sign=1 if 'auc' in metric else -1
                seeds={a:sign*(info[a]-se[a]) for a in info}
                pairs.append(dict(**h,model=key,minutes=30*j,ref=rk,ref_minutes=30*i,metric=metric,
                    **ci(sign*(mid-ref),sign*(f-e)),**seeds))
    return summary,pairs

def save(name,rows):
    with (OUT/name).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n');w.writeheader();w.writerows(rows)
def main():
    global DEV
    os.umask(0o077);OUT.mkdir(parents=True,exist_ok=True)
    t.set_num_threads(2);t.set_num_interop_threads(1);t.backends.cuda.matmul.allow_tf32=False
    t.backends.cudnn.allow_tf32=False
    if DEV=='cuda':log('GPU',t.cuda.get_device_name())
    meta=build();train=data(meta,'train');dev=data(meta,'dev')
    hold={k:data(meta,k) for k in ('R','Y')}
    results={p:{k:[] for k in KINDS} for p in hold}
    fitlog={}
    for seed in SEEDS:
        for kind in KINDS:
            if DEV=='cpu' and '--cpu' not in sys.argv:
                DEV=choose()
                if DEV!='cpu':
                    conv=lambda v:tuple(a.to(DEV) if t.is_tensor(a) else a for a in v)
                    meta,train,dev=map(conv,[meta,train,dev])
                    hold={k:conv(v) for k,v in hold.items()}
            log('start',kind,seed,DEV)
            m,r=fit(meta,kind,train,dev,seed)
            fitlog[f'{kind}_{seed}']=r
            for p,dt in hold.items():
                out,_=evaluate(m,dt,seed==SEEDS[0] and p=='R')
                results[p][kind].append(out)
    summary=[];pairs=[]
    for p,dt in hold.items():
        a,b=summarize(p,dt,results[p])
        summary.extend(a);pairs.extend(b)
        for r in a:
            if r['noise']=='all' and r['minutes']!=30 and r['metric'] in ('mae','feedback_auc','order_auc_feedback'):
                print(p,r['model'],r['minutes'],r['metric'],round(r['estimate'],5),flush=True)
    save('sim_metrics.csv',summary);save('sim_pairs.csv',pairs)
    fitlog['hash']={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in (D/'sim.py',Path(S.__file__))}
    fitlog['train_rows']=len(train[0]);fitlog['selection_rows']=len(dev[0])
    (OUT/'sim_fit.json').write_text(json.dumps(fitlog,indent=2)+'\n')
    log('complete',len(summary),len(pairs))
if __name__=='__main__':main()
