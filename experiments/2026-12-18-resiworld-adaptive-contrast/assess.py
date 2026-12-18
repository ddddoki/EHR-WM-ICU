"""Paired benchmark on locked panels and a new independent simulation."""
from fresh import pre,P,OUT,HOME,OLD,SEEDS,DESIGN,tr,EQ,get,load,extract,combine,checked,start,Gate
from learn import NAMES,Residual,strength
import csv,json,time,numpy as np,torch as t
from itertools import product
PANELS=['fresh','original','novel','weak','none']
NAMES2=NAMES+('factual_cs',)
def inputs(part,seed):
    if part!='fresh':return get(part,seed)
    with np.load(P/'fresh.npz') as a,np.load(P/f'fresh_{seed}.npz') as b:
        f={k:t.from_numpy(a[k]) for k in a.files}
        f.update({k:t.from_numpy(b[k]) for k in b.files})
        return f
def output(q,u):return combine(checked(q),u).reshape(-1,3,8).numpy()
@t.no_grad()
def predict(part,seed):
    f=inputs(part,seed);strength0=strength(f)
    m=load(tr.Heads(),EQ/f'E_{seed}.pt')
    w,x,u=extract(f,m)
    w2,x2,_=extract(dict(f,future=f['future'].flip(1),y=t.zeros_like(f['y'])),m)
    assert t.equal(w,w2) and t.equal(x,x2)
    old=t.load(pre.P/f'gate{seed}.pt',map_location='cpu',weights_only=True)
    new=t.load(P/f'model{seed}.pt',map_location='cpu',weights_only=True)
    for key in ['mu','sd']:t.testing.assert_close(new[key],old[key])
    x=((x-new['mu'])/new['sd']).clamp(-6,6)
    q0=w.exp()
    q={'E':q0}
    for name in ('dense','sparse'):
        g=Gate(x.shape[1],name);g.load_state_dict(old[name]);g.eval()
        q[name]=g(w,x)
    top=q0.topk(2,dim=1).indices
    v=t.zeros_like(q0).scatter_(1,top,q0.gather(1,top))
    q['top2']=v/v.sum(1,keepdim=True)
    for key in NAMES2:
        kind='factual' if key=='factual_cs' else key
        gate=Residual(x.shape[1],kind)
        gate.load_state_dict(new[key]);gate.eval()
        q[key]=gate(w,strength0,x)
        if key=='projected':
            keep=gate
            update=gate.correction(x)
        if key!='unguarded' and part=='none':assert t.equal(q[key],q0)
    preds={key:output(v,u) for key,v in q.items()}
    b=load(tr.Heads(),EQ/f'D0_45_{seed}.pt')
    pw,_,pu=extract(f,b)
    preds['pair']=output(pw.exp(),pu)
    preds['GRU']=f['GRU'].numpy()
    if part!='fresh':
        with np.load(pre.P/f'output_{part}_{seed}.npz') as z:
            for k in ['pair','E','dense','sparse','top2','GRU']:
                np.testing.assert_allclose(preds[k],z[k],atol=2e-6)
    assert all(np.isfinite(arr).all() for arr in preds.values())
    return preds,q,(w,strength0,update,keep,u),f['y'].numpy().astype(float)
def errors(a,y,n):
    def contrast(x):return x[...,[0,0,1],:]-x[...,[1,2,2],:]
    return abs(contrast(np.concatenate([a.mean(0,keepdims=True,dtype=float),a]))-contrast(y)).mean((-1,-2)).reshape(4,16,n)
def shifts(gates,y,n,seed):
    rng=np.random.default_rng(seed)
    rotations=np.stack([rng.choice(np.arange(1,n),20,replace=False) for _ in range(16)],axis=1)
    scores=[]
    for rot in rotations:
        idx=(n*np.arange(16)[:,None]+(np.arange(n)[None]+rot[:,None])%n).flatten()
        assert np.all(idx!=np.arange(len(idx)))
        scores.append(errors(np.stack([output(m.route(w,r,d[idx]),u) for w,r,d,m,u in gates]),y,n))
    return np.mean(scores,0)
def dump(name,keys,rows):
    with (OUT/(name+'.csv')).open('w',newline='') as f:
        wr=csv.writer(f,lineterminator='\n');wr.writerow(keys);wr.writerows(rows)
F=np.array([1 if k else -1 for k,_,_,_ in DESIGN])
L=np.array([1 if sd<.4 else -1 for _,_,sd,_ in DESIGN])
groups={'all':np.ones(16)/16,'feedback':(F>0)/8,'linear':(F<0)/8,'low':(L>0)/8,'high':(L<0)/8}
for k,a in [('feedback',1),('linear',-1)]:
    for l,b in [('low',1),('high',-1)]:groups[k+'_'+l]=((F==a)&(L==b))/4
inter={'feedback_minus_linear':F/8,'low_minus_high':L/8,'feedback_x_low':F*L/4}
def diff(x,s):
    v=x.mean(2)@s
    half=1.96*np.sqrt(x[0].var(axis=1,ddof=1)@np.square(s)/x.shape[-1])
    return [v[0],v[0]-half,v[0]+half,*v[1:]]
@t.no_grad()
def main():
    start();tic=time.time()
    rows=[];eff=[];mix=[];cells=[];interaction=[]
    for panel_id,part in enumerate(PANELS):
        fits=[predict(part,s) for s in SEEDS]
        y=fits[0][3];n=len(y)//16
        assert all(np.array_equal(z[3],y) for z in fits)
        err={k:errors(np.stack([z[0][k] for z in fits]),y,n) for k in fits[0][0]}
        err['shuffled']=shifts([z[2] for z in fits],y,n,54070+panel_id)
        if part=='none':assert np.array_equal(err['E'],err['projected'])
        base=np.stack([z[1]['E'].numpy() for z in fits]).astype(float).reshape(3,16,n,4)
        for k in fits[0][1]:
            v=np.stack([z[1][k].numpy() for z in fits]).astype(float).reshape(3,16,n,4)
            for g,s in groups.items():
                def stat(a):return a.mean((0,2))@s
                support=(v>1e-7).sum(-1)
                mix.append([part,k,g,stat(support),stat(1/np.square(v).sum(-1)),stat(support<4),
                            .5*stat(abs(v-base).sum(-1)),*[stat(v[...,i]) for i in range(4)]])
        for k,x in err.items():
            for j,c in enumerate(DESIGN):cells.append([part,k,j,*c,n,*x.mean(-1)[:,j],*diff(x-err['projected'],np.eye(16)[j])])
            for g,s in groups.items():
                vals=x.mean(-1)@s
                rows.append([part,k,g,*vals])
        pairs=[(k,'projected') for k in err if k!='projected']+[('E',k) for k in NAMES2 if k!='projected']+[('E','sparse'),('E','dense'),('E','top2')]
        for ref,model in pairs:
            d=err[ref]-err[model]
            for g,s in groups.items():
                vals=diff(d,s);a=err[ref][0].mean(-1)@s;b=err[model][0].mean(-1)@s
                eff.append([part,ref,model,g,a,b,100*vals[0]/a,*vals])
                if g=='all' and (ref=='E' or model=='projected' and ref in ('sparse','dense','GRU','shuffled')):
                    print(part,ref,model,round(b,7),round(100*vals[0]/a,3),sum(np.array(vals[3:])>0),flush=True)
            for g,s in inter.items():interaction.append([part,ref,model,g,*diff(d,s)])
        print('scored',part,round(time.time()-tic,1),flush=True)
    delta=['gain','lo95','hi95','gain1203','gain1204','gain1205']
    fields=['mae','mae1203','mae1204','mae1205']
    dump('effects',['panel','ref','method','group','mae_ref','mae_method','gain_pct',*delta],eff)
    dump('interactions',['panel','ref','method','contrast',*delta],interaction)
    dump('weights',['panel','method','group','active','effective','reduced','tv','direct','min10','min45','min90'],mix)
    dump('mae',['panel','method','group',*fields],rows)
    dump('cells',['panel','method','index','feedback','timing','sd','cv','n',*fields,*delta],cells)
    print('scoring complete',flush=True)
if __name__=='__main__':main()
