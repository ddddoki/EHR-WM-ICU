"""Exploratory direction and information-coverage checks, not used for tuning."""
from metrics import *
v=np.load('data.npz')
m=np.load('meta_reserved.npz')
g=v['test_g'];d=v['test_du']
pr={'Original':v['test_base']}
for k,z in zip(arms,np.load('chosen.npz')['full'].mean(0)):pr[k]=pr['Original']+z
report={}
for k,subset in [('all',g>=0),('no_history',g==0),('history',g>0),('high_info',g>=.5),('increase',d>0),('reduce',d<0)]:
    mask=m['stable'][:,:2]&subset[:,None]&(abs(d)>.03)[:,None]
    sel=mask.any(1)
    def mean(z):
        return np.where(mask,z,0).sum(1)[sel]/mask.sum(1)[sel]
    y=m['y'][:,:2]
    diff={j:(z[:,:2]-v['test_hold'][:,:2])*np.sign(d[:,None]) for j,z in pr.items()}
    p=m['p'][sel]
    report[k]=dict(absolute=paired({j:mean(abs(u)) for j,u in diff.items()},p),
        signed=paired({j:mean(u) for j,u in diff.items()},p),
        positive=paired({j:mean(u>0) for j,u in diff.items()},p),
        error=paired({j:mean(abs(u[:,:2]-y)) for j,u in pr.items()},p))
    print(k,len(np.unique(p)),len(p),[round(report[k][key]['models'][j][0],4) for key in ['signed','positive','error'] for j in ['Original','Joint']],np.round(report[k]['error']['differences']['Joint']['Original'],5))
ev=dataset('reserved');a=dataset('dev')
p=ev['p'];y=ev['y']
mask=cohort('reserved')[2];q=g[mask]
zz=np.load('chosen.npz')
def updated(dt,sp,k):
    keep=cohort(sp)[2]
    h=dt['x'].copy()
    z=zz['oof'][k] if sp=='dev' else zz['full'][:,k].mean(0)
    h[:,1]+=z[keep,3:].mean(1)/10
    return h
w=wts(a['p'],np.arange(len(a['p'])))
s={'Logistic':expit(ev['x']@logistic(a['x'],a['y'],w))}
for k,n in enumerate(arms):
    s['longitudinal' if n=='Joint' else n]=expit(updated(ev,'reserved',k)@logistic(updated(a,'dev',k),a['y'],w))
for key,c in [('high_either',(q>=.5)),('high_both',(q>=.5)),('history_both',(q>0))]:
    ix=ev['pairs']['matched']['ids']
    ix=ix[c[ix].all(1) if key.endswith('both') else c[ix].any(1)]
    if len(ix)>0:
        z=compare(p,y,ix,s);report[key]=z
        print(key,z['patients'],z['pairs'],np.round(z['delta']['Logistic'],6),[round(z['models'][k][0],4) for k in ['longitudinal','Logistic']])
write('direction.json',report)
