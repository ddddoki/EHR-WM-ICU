"""Build the aggregate scorecard and paired effect plots."""
import json,csv
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
D=Path(__file__).resolve().parent
u,v=[json.loads((D/f'{k}.json').read_bytes()) for k in ['metrics','checks']]
def merge(g,k):return {**u[g][k],**v[g][k]}
for key in ['clean','all']:
    assert u[key]['models']['Full']==v[key]['models']['Full']
with (D/'scores.csv').open('w',encoding='utf8',newline='') as f:
    w=csv.writer(f,lineterminator='\n')
    cols=['auc','ap','brier','bias','pred','pos','neg']
    w.writerow(['group','model','patients','events','prevalence']+cols+[k+s for k in cols[:3] for s in ['_delta','_lo','_hi']])
    for g in ['all','clean','with_intervention','early_clean','dense','stop','reduction']:
        a=u[g]
        data=merge(g,'models') if g in v else a['models']
        vs=merge(g,'vs_original') if g in v else a.get('vs_original',{})
        for k,pt in data.items():
            w.writerow([g,k,a['patients'],a['events'],a['rate']]+[pt[c] for c in cols]+[n for c in cols[:3] for n in vs.get(k,{}).get(c,['','',''])])
plt.rcParams.update({'font.size':10,'text.color':'#203851','axes.labelcolor':'#203851','axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,'axes.edgecolor':'#aabfd0','xtick.color':'#43566c','ytick.color':'#203851','pdf.fonttype':42})
fig,ax=plt.subplots(1,2,figsize=(11,5.4),sharey=True)
fig.subplots_adjust(left=.22,right=.96,wspace=.19,top=.73,bottom=.23)
fig.text(.037,.902,'How well does the model distinguish MAP recovery?',size=17,weight='bold')
fig.text(.037,.827,'Difference in AUROC relative to the original ResiWorld classifier at 75 minutes',size=11)
keys=['GRUTree','EHRTree','Original75','Signed','Full','NoForce','Fixed','Margin']
labs=['GRU + update','EHR-WM + update','Original ResiWorld','Signed adjustment','Full model','Force disabled','Fixed formula','Logistic readout']
for a,g,title in zip(ax,['all','clean'],['All 2,865 events','414 events without reintervention']):
    q=merge(g,'vs_original')
    a.axvline(0,color='#94a6b9',lw=1)
    a.axhspan(3.55,4.45,color='#e4f3f3')
    for i,k in enumerate(keys):
        m,l,h=np.array(q[k]['auc'])*100
        color='#087768' if k=='Full' else ('#a45020' if k in ('Fixed','Margin') else '#466c9a')
        a.errorbar(m,i,xerr=[[m-l],[h-m]],fmt='o',ms=5,c=color,lw=1.5,capsize=3)
    a.set_title(title,pad=9,weight='bold',size=11)
    a.set_yticks(range(len(keys)),labs)
    a.set_ylim(len(keys)-.5,-.5)
    a.tick_params(length=0,pad=6)
    a.grid(axis='x',lw=.5,alpha=.35)
    a.set_xlabel('AUROC difference (percentage points)',labelpad=7)
fig.text(.038,.052,'Paired 95% intervals from 2,500 patient bootstraps. Reintervention is assessed through the last included MAP reading.',size=9)
for ext in ['png','pdf']:fig.savefig(D/('discrimination.'+ext),dpi=150)
