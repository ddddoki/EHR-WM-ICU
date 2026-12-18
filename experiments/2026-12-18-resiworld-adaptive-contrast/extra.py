"""Post hoc simulator-only experiment. One *additional* training-plan outcome per history.
One new locked panel (18,55)/(35,85), swapped and unswapped. All rules fixed before
generating its responses. The history-only gates see neither action-pair identity nor truth at inference.
"""
import numpy as np,torch as t,time,json,copy
from fresh import HOME,P,OUT,OLD,SEEDS,pre,load,sim,EQ,tr,extract,get,checked,combine,start
from learn import Residual,strength
import assess as ev
PAIRS=[(18,55),(35,85)]
KINDS={'pair_l1':'projected','pair_l2':'projected','pair_soft':'soft'}
def build_pair(part,banks,key):
    # Replay RNG exactly for the first action and draw one distinct second action.
    seed,n,_=pre.META[part]
    A=[];Y=[];X=[];V=[];rng2=np.random.default_rng(key)
    for j,(k,timing,sd,cv) in enumerate(pre.DESIGN):
        rng=np.random.default_rng(seed+j)
        rate,H,F,Q=banks[timing]
        idx=rng.choice(np.flatnonzero((Q[:,5]==k)&(Q[:,6]==cv)),size=n)
        rng.normal(size=(n,16))
        a=rng.integers(3,len(pre.U),size=n)
        b=(a-3+rng2.integers(1,len(pre.U)-3,size=n))%(len(pre.U)-3)+3
        assert (a!=b).all() and b.min()>=3 and b.max()<len(pre.U)
        A.append(pre.U[b]);Y.append(F[idx,b]);X.append(pre.U[a]);V.append(F[idx,a])
    return [np.concatenate(d).astype('f') for d in [X,V,A,Y]]
@t.no_grad()
def make_pair(f,m,pair,norm):
    a,ya,b,yb=pair
    np.testing.assert_array_equal(f['y'].numpy(),ya)
    def design(a):
        d=t.as_tensor(np.diff(a,axis=1,prepend=1.),dtype=t.float32)
        lag=t.arange(8)[:,None]-t.arange(16)[None]
        return t.where(lag>=0,d[:,lag.clamp_min(0)],f['future'])
    t.testing.assert_close(design(a),f['future'],rtol=0,atol=0)
    w,x,u=extract(f,m)
    w2,x2,u2=extract(dict(f,future=design(b)),m)
    assert t.equal(w,w2) and t.equal(x,x2)
    return w,strength(f),((x-norm['mu'])/norm['sd']).clamp(-6,6),u-u2,f['y']-t.from_numpy(yb)
def fit(seed,k,dev,val):
    t.manual_seed(seed)
    m=Residual(dev[2].shape[1],KINDS[k])
    opt=t.optim.AdamW(m.parameters(),lr=.0015,weight_decay=.001)
    rng=t.Generator().manual_seed(seed)
    best=np.inf;curve=[]
    def loss(q,u,y):
        residual=combine(q,u)-y
        return residual.square().mean() if k=='pair_l2' else residual.abs().mean()
    for ep in range(25):
        if ep>0:
            if ep==18:opt.param_groups[0]['lr']*=.25
            for ix in t.randperm(len(dev[0]),generator=rng).split(320):
                opt.zero_grad(set_to_none=True)
                cost=loss(m(*[v[ix] for v in dev[:3]]),dev[3][ix],dev[4][ix])
                cost.backward();t.nn.utils.clip_grad_norm_(m.parameters(),1.);opt.step()
        with t.no_grad():
            q=checked(m(*val[:3])) if ep else val[0].exp()
            score=float(loss(q,val[3],val[4]))
        curve.append(score)
        if score<best:best=score;be=ep;state=copy.deepcopy(m.state_dict())
    return state,{'objective':'MSE' if k=='pair_l2' else 'MAE','epoch':be,'curve':curve}
def train():
    banks={p:pre.bank(p) for p in ('old','recent')}
    trainpair=build_pair('fit',banks,409131);selectpair=build_pair('choose',banks,409231)
    for seed in SEEDS:
        norm=t.load(P/f'model{seed}.pt',map_location='cpu',weights_only=True)
        m=load(tr.Heads(),EQ/f'E_{seed}.pt')
        dev=make_pair(get('fit',seed),m,trainpair,norm)
        val=make_pair(get('choose',seed),m,selectpair,norm)
        info={'seed':seed,'script':tr.sha(HOME/'extra.py')};parameters={}
        for k in KINDS:
            parameters[k],info[k]=fit(seed,k,dev,val)
            print(seed,k,info[k]['epoch'],flush=True)
        t.save(parameters,P/f'paired{seed}.pt')
        (OUT/f'paired{seed}.json').write_text(json.dumps(info,indent=2)+'\n')
    print('extra training complete',flush=True)
@t.no_grad()
def confirm_panel():
    pre.META['confirm']=(99320,512,1.)
    banks={p:sim(p,PAIRS) for p in ('old','recent')}
    x,a,y=pre.panel('confirm',banks)
    x,j,hist,yh,sd,future=pre.make_inputs(x,a)
    assert len(x)==8192
    for seed in SEEDS:
        z=pre.encode('confirm',seed,x,j,a)
        gru=load(pre.GRU(),pre.OLD/f'gru{seed}.pt')
        rows=[]
        for xx,aa in zip(x.split(512),t.from_numpy(a).split(512)):
            u=aa.reshape(-1,8)
            rows.append(gru(xx.repeat_interleave(3,0),t.stack([u,u*0],2)).reshape(-1,3,8))
        np.savez(P/f'confirm_{seed}.npz',z=z.numpy(),GRU=t.cat(rows).numpy(),hist=hist.numpy(),
                 yh=yh.numpy(),sd=sd.numpy(),future=future.numpy(),y=y)
        print('confirmation data',seed,flush=True)
@t.no_grad()
def evaluate():
    effects=[];detail=[];weight=[]
    for part in ['confirm',*ev.PANELS]:
        preds={};qs={}
        for seed in SEEDS:
            if part=='confirm':
                with np.load(P/f'confirm_{seed}.npz') as z:f={k:t.from_numpy(z[k]) for k in z.files}
            else:f=ev.inputs(part,seed)
            y=f['y'].numpy().astype(float)
            head=load(tr.Heads(),EQ/f'E_{seed}.pt')
            w,x,u=extract(f,head)
            norm=t.load(P/f'model{seed}.pt',map_location='cpu',weights_only=True)
            old=t.load(pre.P/f'gate{seed}.pt',map_location='cpu',weights_only=True)
            new=t.load(P/f'paired{seed}.pt',map_location='cpu',weights_only=True)
            x=((x-norm['mu'])/norm['sd']).clamp(-6,6)
            weights={'E':w.exp()}
            for k,kind in list(KINDS.items())+[('projected','projected'),('soft','soft')]:
                gate=Residual(x.shape[1],kind)
                gate.load_state_dict(new[k] if k in new else norm[k])
                weights[k]=gate(w,strength(f),x)
                if part=='none':assert t.equal(weights[k],weights['E'])
            for k in ['sparse','dense']:
                g=ev.Gate(x.shape[1],k);g.load_state_dict(old[k])
                weights[k]=g(w,x)
            dm=load(tr.Heads(),EQ/f'D0_45_{seed}.pt')
            wd,_,ud=extract(f,dm)
            for k,q in weights.items():
                preds.setdefault(k,[]).append(ev.output(q,u))
                qs.setdefault(k,[]).append(q.numpy())
            preds.setdefault('GRU',[]).append(f['GRU'].numpy())
            preds.setdefault('pair',[]).append(ev.output(wd.exp(),ud))
        n=len(y)//16
        err={k:ev.errors(np.stack(v),y,n) for k,v in preds.items()}
        for k,v in qs.items():
            prob=np.stack(v).reshape(3,16,n,4).astype(float)
            for group,s in ev.groups.items():
                def mean(z):return z.mean((0,2))@s
                weight.append([part,k,group,mean((prob>1.e-7).sum(-1)),mean(1/np.square(prob).sum(-1)),*[mean(prob[...,i]) for i in range(4)]])
        pairs=[(k,'pair_l1') for k in err if k!='pair_l1']+[('E',k) for k in ('pair_l2','pair_soft','projected','soft','sparse','dense')]+[('projected','pair_l2')]
        for k,x in err.items():
            for idx in range(16):detail.append([part,k,idx,n,*x.mean(-1)[:,idx]])
        for ref,k in pairs:
            for g,s in ev.groups.items():
                v=ev.diff(err[ref]-err[k],s)
                a=err[ref][0].mean(1)@s;b=err[k][0].mean(1)@s
                effects.append([part,ref,k,g,a,b,100*v[0]/a,*v])
                if ref=='E' and g=='all' and k.startswith('pair'):print(part,k,round(b,7),round(100*v[0]/a,4),flush=True)
    ev.dump('extra_effects',['panel','ref','method','group','mae_ref','mae_method','gain_pct','gain','lo95','hi95','gain1203','gain1204','gain1205'],effects)
    ev.dump('extra_cells',['panel','method','index','n','mae','mae1203','mae1204','mae1205'],detail)
    ev.dump('extra_weights',['panel','method','group','active','effective','direct','min10','min45','min90'],weight)
    print('extra complete',flush=True)
if __name__=='__main__':
    start();train();confirm_panel();evaluate()
