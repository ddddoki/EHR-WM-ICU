"""Conditional paired comparisons. A unit is one independently generated history."""
from prepare import P,OUT,SEEDS,META,TESTS,DESIGN,setup
from gates import sparsemax,combine,checked
import csv,numpy as np,torch as t
from pathlib import Path

F=np.array([1 if k else -1 for k,_,_,_ in DESIGN])
L=np.array([1 if sd<.4 else -1 for _,_,sd,_ in DESIGN])
groups=dict(all=np.ones(16)/16,feedback=(F>0)/8,linear=(F<0)/8,low=(L>0)/8,high=(L<0)/8)
for k,fx in [('feedback',1),('linear',-1)]:
    for n,lx in [('low',1),('high',-1)]:
        groups[k+'_'+n]=((F==fx)&(L==lx))/4
inter={'feedback_minus_linear':F/8,'low_minus_high':L/8,'feedback_x_low':F*L/4}
def table(name,keys,rows):
    with (OUT/(name+'.csv')).open('w',newline='') as f:
        w=csv.writer(f,lineterminator='\n')
        w.writerow(keys);w.writerows(rows)
def contrast(x):return x[...,[0,0,1],:]-x[...,[1,2,2],:]
def errors(p,y,n):
    assert p.shape==(3,len(y),3,8) and y.shape==(16*n,3,8)
    allp=np.concatenate([p.mean(0,keepdims=True,dtype=float),p])
    return abs(contrast(allp)-contrast(y)).mean((-1,-2)).reshape(4,16,n)
def estim(d,w):
    diff=d.mean(2)@w
    se=(d[0].var(1,ddof=1)@(w**2)/d.shape[-1])**.5
    return [diff[0],diff[0]-1.96*se,diff[0]+1.96*se,*diff[1:]]
def shuffled(a,y,n,base):
    # The same donor in all seeds. Only displace the learned per-person term.
    rng=np.random.default_rng(base+200000)
    offs=np.stack([rng.choice(np.arange(1,n),20,replace=False) for _ in range(16)],axis=1)
    rows=[]
    for off in offs:
        idx=(np.arange(16)[:,None]*n+(np.arange(n)[None]+off[:,None])%n).reshape(-1)
        assert not (idx==np.arange(16*n)).any()
        pred=[]
        for z in a:
            logits=t.from_numpy(z['calibrated'])+t.from_numpy(z['delta'][idx])
            w=checked(sparsemax(logits*.25))
            pred.append(combine(w,t.from_numpy(z['paths'])).reshape(-1,3,8).numpy())
        rows.append(errors(np.stack(pred),y,n))
    return np.mean(rows,axis=0)
def score():
    setup()
    effects=[];interactions=[];weights=[];cells=[]
    for part in TESTS:
        base,n,pulse=META[part]
        with np.load(P/f'{part}.npz') as data:y=data['y'].astype(float)
        a=[]
        for seed in SEEDS:
            with np.load(P/f'output_{part}_{seed}.npz') as z:a.append(dict(z))
        names=[k for k in a[0] if k not in ['paths','delta','calibrated'] and not k.startswith('weight_')]
        err={k:errors(np.stack([z[k] for z in a]),y,n) for k in names}
        err['shuffled']=shuffled(a,y,n,base)
        if part=='original':
            assert abs(err['E'][0].mean()-.1177369556451792)<1.e-6
            assert abs(err['GRU'][0].mean()-.11992143)<1.e-6
            assert abs(err['pair'][0].mean()-.11775048933739936)<1.e-6
        for key in names:
            tag='weight_'+key
            if tag not in a[0]:continue
            w=np.stack([z[tag].astype(float) for z in a]).reshape(3,16,n,4)
            support=(w>1e-7).sum(-1)
            eff=1/np.square(w).sum(-1)
            for g,s in groups.items():
                for i,label in enumerate(['pooled',*SEEDS]):
                    def mean(q):
                        v=q.mean(axis=2)@s
                        return v.mean() if i==0 else v[i-1]
                    weights.append([part,key,g,label,mean(support),mean(eff),
                                    *[mean(support==i) for i in range(1,5)],
                                    *[mean(w[...,i]) for i in range(4)]])
        for key,x in err.items():
            for j,c in enumerate(DESIGN):
                cells.append([part,key,j,*c,n,*x[:,:, :].mean(axis=2)[:,j],
                              *estim(x-err['sparse'],np.eye(16)[j])])
        pairs=[(key,'sparse') for key in err if key!='sparse']+[
            ('E','dense'),('global_soft','dense'),('E','global_soft'),('E','global_sparse'),
            ('E','raw_sparse'),('E','top2'),('pair','dense'),('GRU','dense')]
        for ref,method in pairs:
            c=err[ref];v=err[method];d=c-v
            for g,s in groups.items():
                cm=c.mean(2)@s;vm=v.mean(2)@s
                row=estim(d,s)
                effects.append([part,ref,method,g,cm[0],vm[0],100*row[0]/cm[0],*row,*vm[1:]])
                if g=='all' and (ref=='E' or method=='sparse'):
                    print(part,ref,method,round(cm[0],7),round(vm[0],7),*[round(k,7) for k in row],flush=True)
            for g,s in inter.items():
                interactions.append([part,ref,method,g,*estim(d,s)])
    common=['gain','lo95','hi95','gain1203','gain1204','gain1205']
    table('effects',['panel','ref','method','group','mae_ref','mae_method','gain_pct',*common,'method1203','method1204','method1205'],effects)
    table('interactions',['panel','ref','method','interaction',*common],interactions)
    table('weights',['panel','method','group','seed','active','effective','share1','share2','share3','share4','direct','min10','min45','min90'],weights)
    table('cells',['panel','method','cell','feedback','timing','noise','cv','n','mae','mae1203','mae1204','mae1205',*common],cells)
    print('score complete',flush=True)
if __name__=='__main__':score()
