"""Exploratory single-plan training. Infer a low-dimensional step response from ONE factual trajectory.
No simulator parameters, alternative-plan targets or latent regimes used by the fitted gates.
"""
from score import *
from route import fit,proxy,network,signals,norm,Z,passive
def dictionary():
    # Nonnegative low-pass step and an optional delayed compensating component.
    # Discrete filtering after the passive cascade; this is not the nonlinear simulator.
    s=passive()
    rows=[s]
    for delay in (30.,75.,150.):
        a=np.exp(-30/delay);c=t.zeros_like(s)
        for j in range(1,16):c[:,j]=a*c[:,j-1]+(1-a)*s[:,j-1]
        for frac in (.5,.8,1.):rows.append(s-frac*c)
    return t.cat(rows)
@t.no_grad()
def reconstruct(f):
    y=f['y'];A=f['future']
    assert y.shape[1:]==(8,) and A.shape[1:]==(8,16)
    S=dictionary()
    steps=[];error=[]
    for a,v in zip(A.split(256),y.split(256)):
        x=a@S.T
        b=((x*v[:,:,None]).sum(1)+.0005)/(x.square().sum(1)+.0005)
        b=b.clamp(.2,2.)
        err=(v[:,:,None]-x*b[:,None]).square().mean(1)
        # Average comparably good fits, giving the passive explanation less complexity cost.
        scaled=err/(.00008+.03*err.min(1,keepdim=True).values)
        scaled[:,len(passive()):]+=1.
        step=((-scaled).softmax(1)*b)@S[:,:8]
        steps.append(step);error.append(err.amin(1,True).sqrt())
    return t.cat(steps),t.cat(error)
def feature(f,h,model,state):
    w,z,u=extract(f,model);r=strength(f)
    g=Z(signals(h),state['stats'])
    gate=network(g.shape[1]);gate.load_state_dict(state['gate']);gate.eval()
    with t.no_grad():p=gate(g).sigmoid()
    K=model.step(f['z'][:,1])[1][:,:,:8];b=combine(w.exp(),K)
    # Parametric shape change and evidence interact, controlling the routing correction.
    mat=t.cat([b,K.flatten(1),w.exp(),r,h[-1][:,None]],1)
    evidence=t.cat([p,4*p*(1-p),p*b,(1-p)*b],1)
    assert mat.size(1)==46
    return w,r,mat,evidence,K,p
class Head(t.nn.Module):
    def __init__(self,d):
        super().__init__()
        self.net=t.nn.Sequential(t.nn.Linear(d,32),t.nn.SiLU(),t.nn.Linear(32,4))
        t.nn.init.zeros_(self.net[-1].weight);t.nn.init.zeros_(self.net[-1].bias)
    def forward(self,w,r,x):
        return t.where(r==0,w.exp(),pre_sparse(w.exp()+.25*r*self.net(x).tanh()))
from gates import sparsemax as pre_sparse
VARIANTS=['kernel','plain','balanced','smooth','joint','factual']
def fea(a,key):
    return t.cat([a[2],t.zeros_like(a[3]) if key=='plain' else a[3]],1)
def dataset(a,st,k,ds):
    step,err,label,u,target=ds
    return a[0],a[1],Z(fea(a,k),st),a[4],step,err,label,u,target
def objective(k):
    def loss(m,w,r,x,K,step,err,label,u,target):
        q=m(w,r,x)
        diff=combine(q,K)-step
        shape=(diff.abs() if k!='smooth' else (diff**2+.07**2).sqrt()).mean(1,True)
        factual=(combine(q,u)-target).abs().mean(1,True)
        if k=='balanced':shape=shape*(1.3-.6*label)
        if k=='joint':return (shape+factual).mean()
        if k=='factual':return factual.mean()
        return shape.mean()
    return loss
def train_shape():
    start();tic=time.time()
    raw=[data(k) for k in ['fit','choose']]
    hs=[history(v[0]) for v in raw]
    labels=[(*reconstruct(v[-1]),proxy(v[-1])) for v in raw]
    for seed in SEEDS:
        frozen=load(tr.Heads(),EQ/f'E_{seed}.pt')
        state=ck(seed)
        fs=[inputs(k,seed) for k in ['fit','choose']]
        fa=[feature(f,h,frozen,state) for f,h in zip(fs,hs)]
        terms=[a+make(seed,k,frozen,state['norm'])[0][5:] for a,k in zip(labels,['fit','choose'])]
        saved={};info={'seed':seed,'sha':tr.sha(HERE/'shape.py'),'median_rmse':float(labels[0][1].median())}
        for k in VARIANTS:
            sn=norm(fea(fa[0],k))
            ds=[dataset(a,sn,k,d) for a,d in zip(fa,terms)]
            t.manual_seed(seed);net=Head(ds[0][2].shape[1])
            saved[k],info[k]=fit(seed,net,objective(k),*ds)
            saved[k+'_st']=sn
            print(seed,k,info[k]['epoch'],round(time.time()-tic,1),flush=True)
        t.save(saved,P/f'shape{seed}.pt')
        (OUT/f'shape{seed}.json').write_text(json.dumps(info,indent=2)+'\n')
@t.no_grad()
def evaluate(f,h,seed,model):
    st=ck(seed)
    a=feature(f,h,model,st)
    w,x,u=extract(f,model)
    q,p=route(w,x,strength(f),h,st)
    models=t.load(P/f'shape{seed}.pt',map_location='cpu',weights_only=True)
    for k in VARIANTS:
        v=Z(fea(a,k),models[k+'_st'])
        net=Head(v.size(1));net.load_state_dict(models[k]);net.eval()
        q[k]=net(w,a[1],v)
    return q,u
@t.no_grad()
def dev():
    for part in ['D','X','original','confirm']:
        x,_,_,truth=data(part);h=history(x)
        y=truth['y'].numpy().astype(float);n=len(y)//16;preds={}
        for seed in SEEDS:
            f=inputs(part,seed);model=load(tr.Heads(),EQ/f'E_{seed}.pt')
            q,u=evaluate(f,h,seed,model)
            for k,v in q.items():preds.setdefault(k,[]).append(ev.output(v,u))
        e={k:ev.errors(np.stack(b),y,n) for k,b in preds.items()}
        for k in ['single_l1',*VARIANTS]:
            print(part,k,*[round(100*ev.diff(e['E']-e[k],s)[0]/(e['E'][0].mean(1)@s),2) for g,s in ev.groups.items() if g in ['all','linear','feedback','feedback_low','feedback_high','linear_low','linear_high']],flush=True)
if __name__=='__main__':train_shape();dev()
