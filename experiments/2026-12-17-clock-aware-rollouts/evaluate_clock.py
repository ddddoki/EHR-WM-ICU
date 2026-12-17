"""Same event and patient panels as the prior gain study; reserved auxiliary data are scoring targets only."""
from pathlib import Path
from cohort import B,OLD,cohort,wts
from fit import dataset
from memory import logistic,expit
from evaluate import compare
from paired import estimate,point
from scipy.special import ndtr
from sklearn.metrics import roc_auc_score,average_precision_score
import sys,numpy as np,json
G=B/'resiworld_gain_20261217'
sys.path.append(str(G))
from metrics import paired,write
from model import ARMS
V=np.load('clock.npz');S=np.load('scores.npz');A=np.load('audit.npz')
M=np.load(G/'meta_reserved.npz')
flag=A['flag']>0;delta=A['delta']
p=M['p'];y=M['y'];b=M['b']
index={'Original':V['test_base']};hold={'Original':V['test_hold']}
for k,arr in [('GRU','GRU'),('EHR','EHR')]:
    index[k]=np.load(B/'resiworld_compensation_20261217/panel.npz')[arr]*15+75
    hold[k]=np.load(G/'hold.npz')[arr]*15+75
for j,k in enumerate(ARMS):
    index[k]=S['index'][:,j].mean(0);hold[k]=S['hold'][:,j].mean(0)
for j,k in enumerate((1203,1204,1205)):
    index[str(k)]=S['index'][j,-1];hold[str(k)]=S['hold'][j,-1]
assert np.allclose(index['State']-hold['State'],index['Original']-hold['Original'],atol=.0001)
def stats(values,p1,p2=None):
    return paired(values,p1,p2,refs=('Full','Off'))
def state_scores():
    res={}
    scores=S['state'].astype(float)
    for name,mask in [('all',M['obs'].any(1)),('early',M['stable'][:,:2].any(1)),('recovery',cohort('reserved')[2])]:
        v=flag[mask];z=delta[mask];patients=p[mask]
        wt=wts(patients,np.arange(len(patients)))
        e={'Visible':abs(z)};delay={'Visible':abs(z[v])};sq={'Visible':z**2};qq={}
        for j,arm in enumerate(ARMS):
            gate,mu,sd=scores[:,j,mask,:].transpose(2,0,1)
            avg=(gate*mu).mean(0)
            prob=gate.mean(0)
            qq[arm]=dict(auc=roc_auc_score(v,prob,sample_weight=wt),ap=average_precision_score(v,prob,sample_weight=wt),
                brier=np.average((prob-v)**2,weights=wt),mean_prob=np.average(prob,weights=wt))
            e[arm]=abs(z-avg);sq[arm]=(z-avg)**2
            delay[arm]=e[arm][v]
        res[name]=dict(mae=stats(e,patients),mse=stats(sq,patients),late_mae=stats(delay,patients[v]),gate=qq,
            prevalence=np.average(v,weights=wt))
    write('state.json',res)
def action():
    result={}
    rows=M['pairs'];i,j,k,same=rows.T
    for key,mask in [('cross',same==0),('within',same==1),('late_cross',(same==0)&(flag[i]|flag[j])),
        ('late_within',(same==1)&(flag[i]|flag[j])),('notlate_within',(same==1)&~(flag[i]|flag[j]))]:
        u,v,h,_=rows[mask].T
        def diff(z):return z[u,h]-z[v,h]-(b[u]-b[v])
        truth=diff(y)
        z=stats({tag:abs(diff(q)-truth) for tag,q in index.items()},p[u],None if same[mask].all() else p[v])
        z['sign']=stats({tag:(diff(q)*truth>0)+.5*(diff(q)*truth==0) for tag,q in index.items()},p[u],None if same[mask].all() else p[v])['models']
        result[key]=z
    early=M['stable']&(np.arange(8)<2)
    late=M['obs']&(np.arange(8)>=3)
    for key,mask in [('early',early),('late',late),('stable_late',late&M['stable']),('early_delay',early&flag[:,None]),
                     ('early_visible',early&~flag[:,None]),('late_delay',late&flag[:,None]),('late_visible',late&~flag[:,None])]:
        use=mask.any(1)
        def avg(x):return np.where(mask,x,0).sum(1)[use]/mask.sum(1)[use]
        err={k:avg(abs(q-y)) for k,q in index.items()}
        z=stats(err,p[use])
        z['separation']=stats({k:avg(abs(q-hold[k])) for k,q in index.items()},p[use])
        z['hold_cost']=stats({k:avg(abs(hold[k]-y))-err[k] for k in index},p[use])
        result[key]=z
    for k,v in result.items():
        print(k,v['patients'],v['n'],*[round(v['models'][m][0],5) for m in ['Original',*ARMS,'GRU','EHR']],flush=True)
    write('action.json',result)
def recovery():
    dev,ev=dataset('dev'),dataset('reserved')
    im=cohort('dev')[2];it=cohort('reserved')[2]
    f=flag[it];p=ev['p'];y=ev['y']
    w=wts(dev['p'],np.arange(len(dev['p'])))
    ref=np.load(OLD/'refs.npz')
    q={k:ref[label].astype(float) for k,label in [('Original','Original75'),('GRU','GRUTree'),('EHR','EHRTree')]}
    def read(x,r):return expit(r@logistic(x,dev['y'],w))
    q['Logistic']=read(dev['x'],ev['x'])
    np.testing.assert_allclose(q['Logistic'],np.load(B/'resiworld_longitudinal_20261217/predictions.npz')['Logistic'],atol=1e-7)
    def corrected(d,sel,v,pre):
        x=d['x'].copy()
        x[:,1]+=(v[sel,3:]-V[pre+'base'][sel,3:]).mean(1)/10
        return x
    for j,k in enumerate(ARMS):
        x=corrected(dev,im,S['oof'][j],'')
        q[k]=read(x,corrected(ev,it,index[k],'test_'))
    for k in ['1203','1204','1205']:
        q[k]=read(x,corrected(ev,it,index[k],'test_'))
    out={}
    m=ev['pairs']['matched']['ids']
    for key,ij in [('matched',m),('one_use',ev['pairs']['one_use']['ids']),('separate',ev['pairs']['separate']['ids']),
        ('any_delay',m[f[m].any(1)]),('both_delay',m[f[m].all(1)]),('no_delay',m[~f[m].any(1)])]:
        if len(ij)<20:continue
        vals=dict(q);vals['longitudinal']=vals.pop('Full')
        d=compare(p,y,ij,vals)
        for tag in ['models','changes','delta']:d[tag]['Full']=d[tag].pop('longitudinal')
        i,j=ij.T
        def rank(v):return np.sign(v[i]-v[j])
        d['changed']={k:[int((rank(q['Full'])>rank(q[k])).sum()),int((rank(q['Full'])<rank(q[k])).sum())] for k in ['Off','Logistic','Original']}
        out[key]=d
        print(key,d['patients'],d['pairs'],*[round(d['models'][m][0],5) for m in ['Original','Logistic',*ARMS]],flush=True)
    pr={k:v for k,v in q.items() if not k.isdigit()};pr['Original75']=pr.pop('Original')
    d=estimate(y,p,pr,list(pr))
    for k in ['models','vs_original','full_vs']:d[k]['Original']=d[k].pop('Original75')
    d['delta']=d.pop('full_vs');d['delta'].pop('Full')
    out.update(overall=d,late=int(f.sum()))
    write('recovery.json',out)
if __name__=='__main__':
    write('selection.json',json.loads(str(S['selection'])))
    action();recovery();state_scores()
