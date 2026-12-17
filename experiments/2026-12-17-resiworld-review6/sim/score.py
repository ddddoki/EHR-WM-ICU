from pathlib import Path
import csv,json
import numpy as np
D=Path(__file__).resolve().parent
def write(name,rows):
    with open(D/name,'w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys());w.writeheader();w.writerows(rows)
def vec(x):
    return x.reshape(len(x),-1)
def relative(p,y):
    e=np.mean(vec(p-y)**2,1);d=np.mean(vec(y)**2,1)
    a=np.sqrt(e.mean()/d.mean())
    return a+(e-d*a*a)/(2*a*d.mean())
def stats(p,y):
    def c(q):return q-q[:,[1,2,0]]
    return dict(trajectory=relative(p,y),contrast=relative(c(p),c(y)),
      withdrawal_taper=relative(c(p)[:,0],c(y)[:,0]),withdrawal_restore=relative(c(p)[:,2],c(y)[:,2]),
      taper_restore=relative(c(p)[:,1],c(y)[:,1]),
      absRMSE=np.mean(vec(p-y)**2,1),absContrastRMSE=np.mean(vec(c(p)-c(y))**2,1))
def fmt(st):
    a={k:float(v.mean()) for k,v in st.items()}
    for k in ['absRMSE','absContrastRMSE']:a[k]=a[k]**.5
    return a
def diff(st,ref):
    z={}
    for k in ['trajectory','contrast']:
        v=st[k]-ref[k];a=v.mean();b=v.reshape(-1,2048);e=1.96*np.sqrt(b.var(1,ddof=1).sum()/2048)/len(b)
        z.update({k:a,k+'_lo':a-e,k+'_hi':a+e})
    return z
seeds=[1203,1204,1205]
cases=json.loads((D/'fit1203.json').read_text())['cases']
assert len(cases)==20
nps=[np.load(D/('pred%d.npz'%s)) for s in seeds]
for k in ['truth','population','oracle']:
    assert all(np.allclose(nps[0][k],q[k],rtol=1.e-5,atol=1.e-6) for q in nps)
z={k:np.array([q[k] for q in nps],float) for k in nps[0].files}
assert all(q.shape==(3,20,2048,3,8) and np.isfinite(q).all() for q in z.values())
Y=z.pop('truth')[0]
pooled=[];cell=[];paired=[]
for ix,seed in enumerate(seeds+['ensemble']):
    ps={k:q.mean(0) if ix==3 else q[ix] for k,q in z.items()}
    for j,case in enumerate(cases):
        for k,v in ps.items():
            cell.append(dict(seed=seed,model=k,cell=j+1,history=case[0],dt=case[1],cv=case[2],sd=case[3],A=case[4],feedback=case[5],**fmt(stats(v[j],Y[j]))))
    for name,idx in [('region15',list(range(15))),('highinfo',[15]),('weakpressure',[16]),('richproxy',[17]),('feedback_lowinfo',[18]),('feedback_moreinfo',[19])]:
        m={k:stats(v[idx].reshape(-1,3,8),Y[idx].reshape(-1,3,8)) for k,v in ps.items()}
        for k,r in m.items():
            pooled.append(dict(seed=seed,model=k,group=name,**fmt(r)))
            if k!='replay':paired.append(dict(seed=seed,ref=k,group=name,**diff(m['replay'],r)))
            if name=='region15':print(seed,k,round(r['trajectory'].mean(),5),round(r['contrast'].mean(),5))
write('pooled.csv',pooled);write('paired.csv',paired);write('percell.csv',cell)
