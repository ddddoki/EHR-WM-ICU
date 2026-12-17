"""Fixed history substitution, identical model training, patient-level paired evaluation."""
from pathlib import Path
import json
import numpy as np
from fit import dataset,fitdata,root,wts
from memory import memory,update,expit
from evaluate import compare
from cohort import OLD
from paired import estimate,point
D=Path(__file__).resolve().parent
def save(file,x):
    (D/file).write_text(json.dumps(x,default=lambda a:a.item(),allow_nan=False,indent=2))
def summary(v):
    return dict(n=len(v),mean=v.mean(),mean_abs=abs(v).mean(),median_abs=np.median(abs(v)),
        p90_abs=np.quantile(abs(v),.9),over1mm=int((abs(v)>1).sum()),over5mm=int((abs(v)>5).sum()))
def get(s):
    d=dataset(s)
    z=np.load(D/f'adjust_{s}.npz')
    r=d['rows'];mapping=z['mapping'];a=z['delta']
    check=np.load(D/f'trace_{s}.npz')['check']
    np.testing.assert_allclose(check[mapping],r[:,2:],atol=1.e-6)
    diff=a.mean(0)
    changed=check[:,7]>0
    assert np.max(abs(a[:,~changed,0]))<1e-3
    corr=diff[:,0];correction=corr[:,1]-.5*corr[:,0]
    before=check[:,4]-.5*(check[:,0]+check[:,3])
    stats=dict(unique=len(check),changed=int(changed.sum()),zero_max=abs(a[:,~changed,0]).max(),
               early=summary(corr[changed,0]),late=summary(corr[changed,1]),
               rebound=summary(correction[changed]),
               four_minus_direct=summary((diff[:,0,1]-diff[:,2,1])[changed]),
               historical_sign_changes=int(((before>=0)!=(before>=correction)).sum()))
    d['delta']=dict(four=diff[mapping,0],pre=diff[mapping,1],direct=diff[mapping,2],reverse=-diff[mapping,0],
        raw=np.zeros((len(r),2)),**{f'seed{1203+i}':v[mapping,0] for i,v in enumerate(a)})
    return d,stats
def apply(d,key):
    r=d['rows'].copy();r[:,5:7]-=d['delta'][key]
    return dict(d,rows=r)
def train(dev,ev):
    scores={};constants={}
    for key in dev['delta']:
        r,ref,y,w,tr,prior,b=next(fitdata(apply(dev,key),apply(ev,key)))
        if key=='raw':scores['Logistic']=expit(prior[~tr])
        for mode in (['longitudinal','recent','only'] if key in ['raw','four'] else ['longitudinal']):
            name=key if mode=='longitudinal' else key+'_'+mode
            X=memory(r,len(y),ref,12,mode)
            if mode=='only':X=X[:,12:]
            z,beta=update(X,tr,y,w,prior,.003)
            scores[name]=z[~tr]
            if name=='four':
                constants=dict(anchor=b.tolist(),early=ref[0].tolist(),rebound=ref[1].tolist(),longitudinal=beta.tolist())
    prev=np.load(root/'predictions.npz')
    for k,v in [('Logistic','Logistic'),('raw','longitudinal'),('raw_recent','recent')]:
        np.testing.assert_allclose(scores[k],prev[v],atol=1.e-10,rtol=0)
    scores['context']=prev['context']
    scores['Original75']=np.load(OLD/'refs.npz')['Original75'].astype(float)
    save('weights.json',constants)
    np.savez_compressed('predictions.npz',**scores)
    return scores
def paired_stats(p,y,ij,scores):
    # Previous helper uses "longitudinal" for the focal model.
    z=dict(scores);z['longitudinal']=z.pop('four')
    out=compare(p,y,ij,z)
    for k in ['models','changes','delta']:out[k]['four']=out[k].pop('longitudinal')
    i,j=ij.T
    a=np.sign(scores['four'][i]-scores['four'][j])
    out['flips']={}
    for k in ['raw','Logistic','Original75','direct']:
        b=np.sign(scores[k][i]-scores[k][j])
        out['flips'][k]=dict(better=int((a>b).sum()),worse=int((a<b).sum()),equal=int((a==b).sum()))
    return out
def main():
    dev,devstats=get('dev');ev,evstats=get('reserved')
    scores=train(dev,ev);p=ev['p'];y=ev['y'];r=ev['rows']
    i=r[:,0].astype(int)
    hist=np.bincount(i,minlength=len(y))>0
    edited=np.bincount(i,weights=r[:,9],minlength=len(y))>0
    assert np.array_equal(scores['four'][~hist],scores['Logistic'][~hist])
    out=dict(dev=devstats,reserved=evstats,paired={},with_edit=int(edited.sum()),
             prob_change=summary((scores['four']-scores['raw'])[edited]*100))
    pairs={k:ev['pairs'][k]['ids'] for k in ['matched','one_use','matched_long','separate','clean']}
    m=pairs['matched']
    pairs['both']=m[hist[m].all(1)]
    pairs['both_changed']=m[edited[m].all(1)]
    pairs['either_changed']=m[edited[m].any(1)]
    for key,pair in pairs.items():
        ans=paired_stats(p,y,pair,scores);out['paired'][key]=ans
        print(key,ans['patients'],ans['pairs'],*[round(ans['models'][k][0]*100,4) for k in ('Original75','Logistic','raw','four','direct')],ans['flips']['raw'],flush=True)
    save('paired_results.json',out)
    z={k:scores[k] for k in ('Original75','Logistic','raw','four','direct','context','pre')}
    z['Full']=z.pop('four')
    q=estimate(y,p,z,list(z))
    q['models']['four']=q['models'].pop('Full')
    q['delta']=q.pop('full_vs');q['delta'].pop('Full')
    q['ci']=q.pop('full_ci');q['vs_original']['four']=q['vs_original'].pop('Full')
    wt=wts(p,np.arange(len(p)))
    for k,v in scores.items():
        if k not in q['models']:q['models'][k]=point(y,v,wt)
    out['overall']=q
    print('overall',q['models']['four'],q['delta']['raw'])
    save('results.json',out)
if __name__=='__main__':main()
