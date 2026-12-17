"""Additional synthetic ablation. Fit weights using only noisy histories and training response targets."""
from information import bank,features,write,H
from resilience import sim,plans,phen
import numpy as np
import torch as t
from torch import nn
import copy
from scipy.stats import rankdata
from information import auc,interval
t.set_num_threads(2)
U=list(plans)
for j in [30,60,90,120,150,180]:
    for v in [.2,.4,.6,.8,1.]:
        if v<1:U.append({0:-v,j:v-1})
        U.extend([{0:-v,j:v*.5},{0:-v,j:v}])
def build(pair,k):
    p=bank(pair,k)
    h=np.stack([sim(p,{0:-1,m:1},1)[:,[1,0],5::6] for m in (30,60)],1)
    y=np.stack([sim(p,u,1)[:,1,5::6] for u in U],1)
    return p,h,y,features(p)[1][:,0,1]
def draw(B,n,seed,num,sd,mode):
    p,h,y,r=B;rg=np.random.default_rng(seed);ix=rg.integers(len(p),size=n)
    z=h[ix,:num]*np.array([1,.2])[None,None,:,None]+sd*rg.normal(size=(n,num,2,16))[:,:,:,1::2]
    a=rg.integers(3,len(U),size=n)
    assert a.min()>2
    if mode=='test':return z.reshape(n,-1),ix
    return t.tensor(z.reshape(n,-1),dtype=t.float32),t.tensor(a,dtype=t.long),t.tensor(y[ix,a],dtype=t.float32)
def fit(tr,va,y,seed):
    t.manual_seed(seed)
    m=nn.Sequential(nn.Linear(tr[0].shape[1],48),nn.SiLU(),nn.Linear(48,16))
    opt=t.optim.AdamW(m.parameters(),lr=.004,weight_decay=.01)
    Y=t.tensor(y,dtype=t.float32).transpose(1,0)
    def loss(x,a,q):
        v=(m(x).softmax(-1)[:, :,None]*Y[a]).sum(1)
        return (v-q).square().mean()
    best=np.inf
    for ep in range(80):
        for i in t.randperm(len(tr[0])).split(128):
            v=loss(*[q[i] for q in tr]);opt.zero_grad();v.backward();opt.step()
        with t.no_grad():v=float(loss(*va))
        if v<best:state=copy.deepcopy(m.state_dict());best=v;epoch=ep+1
    m.load_state_dict(state)
    return m.eval(),epoch
def evaluate(tag,p,y,r,idx,prob,row):
    pred=prob@(r>=.5);hit=r[idx]>=.5;truth=y[idx,:3]
    resp=(prob@y[:,:3].reshape(len(p),-1)).reshape(truth.shape)
    def rel(q,y):return np.linalg.norm(q-y)/np.linalg.norm(y)
    def contrast(q):return q-q[:,[1,2,0]]
    ac=((prob@(p[:,0]<p[:,1])>.5)==(p[idx,0]<p[idx,1])).mean()
    row=dict(**row,model=tag,trajectory=rel(resp,truth),contrast=rel(contrast(resp),contrast(truth)),fraction_MAE=abs(prob@r-r[idx]).mean(),
             AUC=auc(hit,pred),Brier=np.mean((pred-hit)**2),assignment=(.5 if tag=='population' else ac))
    return row,(pred-hit)**2
def run(pair,j,num,sd):
    B=build(pair,4);p,h,y,r=B
    tr=draw(B,320,37100+j,num,sd,'train');va=draw(B,64,38100+j,num,sd,'val')
    z,idx=draw(B,2048,39100+j,num,sd,'test')
    mu=(h[:,:num]*np.array([1,.2])[None,None,:,None]).reshape(16,-1)
    logp=(z@mu.T-.5*(mu*mu).sum(1))/sd**2
    post=np.exp(logp-logp.max(1,keepdims=True));post/=post.sum(1,keepdims=True)
    pop=np.full_like(post,1/16)
    spec=dict(pair=pair,history=num,sd=sd,N=len(idx))
    ensemble=[]
    for seed in (1203,1204,1205):
        m,e=fit(tr,va,y,seed)
        with t.no_grad():q=m(t.tensor(z,dtype=t.float32)).softmax(-1).numpy().astype(float)
        ensemble.append(q)
        rows.append(evaluate('learned',p,y,r,idx,q,dict(**spec,seed=seed,epoch=e))[0])
    base=None
    for tag,q in [('population',pop),('oracle',post),('learned',np.mean(ensemble,0))]:
        row,v=evaluate(tag,p,y,r,idx,q,dict(**spec,seed='ensemble',epoch=0))
        rows.append(row)
        if base is None:base=v
        delta,lo,hi=interval(v-base)
        paired.append(dict(**spec,model=tag,delta_Brier=delta,lo=lo,hi=hi))
        print(pair,num,tag,'Brier',round(row['Brier'],5),'AUC',round(row['AUC'],4),flush=True)
rows=[];paired=[]
for pair in ('10-45','15-90'):
    for j,num,sd in [(18,1,.6),(19,2,.2),(18,1,.2),(19,2,.6)]:run(pair,j,num,sd)
write('learned.csv',rows);write('learned_delta.csv',paired)
sensitivity=[]
for pair in ('10-45','15-90'):
    for k in (2,3,4,5):
        for cv in [.05,.15,.35]:
            P=bank(pair,k);P[:,2:]=[1,k,90]+(P[:,2:]-[1,k,90])*cv/.15
            X=sim(P,plans[0],.5)[:,1]
            fraction=phen(X)[0][:,1]
            for cutoff in (.3,.4,.5,.6,.7):
                hit=fraction>=cutoff
                sensitivity.append(dict(pair=pair,k=k,cv=cv,cutoff=cutoff,event=hit.mean(),flip=(hit[:8]!=hit[8:]).mean(),fraction_gap=abs(fraction[:8]-fraction[8:]).mean()))
write('thresholds.csv',sensitivity)
