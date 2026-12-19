"""Paired selective MAE at 50% of the original patient mass.

Run python -B final_selection.py mimic on the MIMIC host with the archived scores.
Copy only the aggregate results/final_selection.csv to the linked review workspace.
Run python -B final_selection.py eicu there to append/replace that cohort.
The final level shift leaves the original dose response and ranking rule frozen.
The unmodified baseline rankings are the archived best native rules for each
of the two updated baselines. The 5,000 intervals condition on these rankings.
"""
from pathlib import Path
import csv
import os
import sys
for name in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[name]='1'
import numpy as np

ROOT=Path(__file__).resolve().parent
FROZEN=ROOT.parent/'resiworld_frozen_20261219'/'private'
ONLINE=ROOT.parent/'resiworld_online_20261218'/'private'
DRAWS=5000
SEEDS=(1203,1204,1205)
ORDER={'mimic':slice(0,8956),'eicu':slice(8956,None)}
OLD_RISK={'mimic':(6.3716636645017095,6.69946273613211,6.378937127451784),
          'eicu':(6.042289627445959,6.329875049106406,6.037452933756685)}
# These are the published rankings, not a fresh search over scores.
RULE={'mimic':{'gru_adapt':'qwidth','ehr_adapt':'history'},
      'eicu':{'gru_adapt':'gru_err','ehr_adapt':'ehr_adapt_seed'}}

def inputs(site):
    if site=='mimic':
        ev=np.load(ROOT.parent/'resiworld_paths_20261218/clinical/private/events.npz')
        s=ev['part']==2
        y=ev['y'][s,3:].astype(float)
        person=cluster=ev['pid'][s]
        c=np.load(ONLINE/'timecheck.npz')
        eligible=(ev['x'][s,-1,8]==0)&c['aligned60'][s]&np.isfinite(c['map60'][s]).any(1)
    else:
        ev=np.load(ROOT.parent/'resiworld_review6_20261217/eicu/PRIVATE/external.npz')
        y=ev['sy'][:,3:,1].astype(float)
        person,cluster=ev['sp'],ev['s_site']
        eligible=np.isfinite(np.load(ONLINE/'eicu_time.npz')['map60']).any(1)
    i=np.flatnonzero(eligible&np.isfinite(y).any(1))
    panel=np.load(FROZEN/f'{site}_frozen.npz')
    if not np.array_equal(i,panel['idx']):
        raise RuntimeError('Frozen and clinical evaluation orders differ')
    patients,first,j,n=np.unique(person[i],return_index=True,return_inverse=True,return_counts=True)
    groups,g=np.unique(cluster[i],return_inverse=True)
    assert np.array_equal(cluster[i][first][j],cluster[i])
    assert (len(i),len(patients),len(groups))==((8956,1445,1445) if site=='mimic' else (6741,698,49))
    w=1./n[j]
    old=[np.load(ONLINE/f'{site}{s}.npz') for s in SEEDS]
    pred={k:np.stack([a[k][i].astype(float)*15 for a in old]) for k in ('rw_online','gru_adapt','ehr_adapt')}
    q=[np.load(ROOT/'private'/f'out_{s}.npz') for s in SEEDS]
    def stack(k):return np.stack([a[k][ORDER[site]].astype(float) for a in q])
    record=stack('record')
    assert np.max(abs(record-pred['rw_online']))<.002
    for head in ('H','C'):
        pred[head+'_orig_delta']=stack(head)+record-stack('rw')
    names=list(pred)
    loss=np.column_stack([np.nanmean(abs(pred[k].mean(0)-y[i]*15),axis=1) for k in names])
    scores={'total':np.sqrt(np.maximum(panel['total'].astype(float),0)).mean(1)}
    if site=='mimic':
        scores.update(qwidth=panel['qwidth'].astype(float).mean(1),history=panel['history'])
    else:
        scores.update(gru_err=panel['gru_err'],ehr_adapt_seed=(pred['ehr_adapt']/15).std(0).mean(1))
    assert np.isfinite(loss).all() and all(np.isfinite(a).all() for a in scores.values())
    return names,loss,scores,g,w,len(patients)

def ranked(score,loss,cluster,w,draw):
    # Repeat the original patient-weighted cutoff in every bootstrap draw.
    ix=np.argsort(score,kind='stable')
    scores=score[ix]
    left=scores.searchsorted(scores,'left')
    right=scores.searchsorted(scores,'right')
    group,weight,error=cluster[ix],w[ix],loss[ix]
    blocks=[]
    pos=np.arange(len(ix))
    for start in range(0,len(draw),64):
        m=draw[start:start+64,group]*weight
        cum=np.zeros((len(m),len(ix)+1))
        np.cumsum(m,1,out=cum[:,1:])
        target=.5*cum[:,-1]
        cut=(cum[:,1:]<target[:,None]).sum(1)
        a,b=left[cut],right[cut]
        r=np.arange(len(m))
        prior=cum[r,a]
        ratio=((target-prior)/(cum[r,b]-prior)).clip(0,1)
        keep=np.where(pos<a[:,None],1.,np.where(pos<b[:,None],ratio[:,None],0.))
        retained=m*keep/target[:,None]
        assert np.max(abs(retained.sum(1)-1))<1.e-9
        blocks.append(retained@error)
        if not start:
            selected=np.empty_like(w)
            selected[ix]=retained[0]
    return np.vstack(blocks),selected

def run(site):
    names,loss,scores,g,w,npats=inputs(site)
    ng=g.max()+1
    rng=np.random.default_rng(121919)
    draws=np.vstack([np.ones(ng),rng.multinomial(ng,np.full(ng,1/ng),size=DRAWS)])
    risk={};weights={}
    for k,s in scores.items():
        r,weights[k]=ranked(s,loss,g,w,draws)
        for j,name in enumerate(names):risk[name,k]=r[:,j]
    winner='gru_adapt' if site=='mimic' else 'ehr_adapt'
    control=RULE[site][winner]
    original=(risk['rw_online','total'][0],risk[winner,control][0],risk[winner,'total'][0])
    assert np.max(abs(np.array(original)-OLD_RISK[site]))<.00001
    rows=[]
    def compare(kind,left,sel,right,refsel):
        a,b=risk[left,sel],risk[right,refsel]
        change=b-a
        lo,hi=np.quantile(change[1:],[.025,.975])
        row=dict(site=site,events=len(g),patients=npats,clusters=ng,coverage=50,draws=DRAWS,
                 contrast=kind,model=left,selector=sel,ref=right,ref_selector=refsel,
                 mae=a[0],ref_mae=b[0],gain=change[0],gain_pct=100*change[0]/b[0],
                 lo95=lo,hi95=hi,overlap=np.minimum(weights[sel],weights[refsel]).sum())
        rows.append(row)
        print(site,kind,right,sel,refsel,*[round(float(row[k]),6) for k in ('mae','ref_mae','gain_pct','gain','lo95','hi95')])
    compare('original_check','rw_online','total',winner,control)
    for k in ('rw_online','C_orig_delta'):
        compare('same_total','H_orig_delta','total',k,'total')
    for k,sel in RULE[site].items():
        compare('native','H_orig_delta','total',k,sel)
        compare('same_total','H_orig_delta','total',k,'total')
        compare('same_external','H_orig_delta',sel,k,sel)
    return rows

if __name__=='__main__':
    site=sys.argv[1]
    assert site in ORDER
    dest=ROOT/'results'/'final_selection.csv'
    rows=run(site)
    if dest.exists():
        with dest.open(encoding='utf-8-sig') as f:
            rows+=[r for r in csv.DictReader(f) if r['site']!=site]
    rows.sort(key=lambda row:row['site']!='mimic')
    with dest.open('w',encoding='utf8',newline='') as f:
        out=csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n')
        out.writeheader()
        out.writerows(rows)
