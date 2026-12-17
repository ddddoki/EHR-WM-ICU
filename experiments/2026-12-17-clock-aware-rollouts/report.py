import json,csv
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
from pathlib import Path
H=Path(__file__).resolve().parent
a,r,s,d,q=[json.loads((H/(k+'.json')).read_text()) for k in ['action','recovery','state','diagnostics','stage']]
names={'Original':'ResiWorld','Off':'No auxiliary loss','Gate':'Delay flag only','State':'State correction','Full':'Full clock model','Logistic':'3-variable logistic','GRU':'Action GRU','EHR':'EHR-WM'}
with (H/'scorecard.csv').open('w',encoding='utf8',newline='') as f:
    w=csv.writer(f,lineterminator='\n')
    w.writerow(['model','early_mae','late_mae','within_contrast_mae','cross_contrast_mae','late_separation','late_hold_cost','strict_recovery','recovery_auc','recovery_ap','recovery_brier'])
    for k,label in names.items():
        err=[a[x]['models'][k][0] for x in ['early','late','within','cross']]+[a['late'][tag]['models'][k][0] for tag in ('separation','hold_cost')] if k!='Logistic' else ['']*6
        w.writerow([label,*err,r['matched']['models'][k][0],*[r['overall']['models'][k][z] for z in ['auc','ap','brier']]])
    for k in ['Staged','Direct']:
        w.writerow([k,*[q[x]['models']['Full'][0] for x in ['early','late','within','cross']],q['late']['sep']['Full'][0],'',q[k]['models']['longitudinal'][0],*[q[k]['overall'][z] for z in ['auc','ap','brier']]])
fig,axes=plt.subplots(1,3,figsize=(13.2,5.15))
fig.subplots_adjust(top=.69,bottom=.21,left=.16,right=.98,wspace=.32)
fig.text(.025,.91,'Does supervision from delayed records improve treatment-response prediction?',fontsize=16,weight='bold',color='#173048')
fig.text(.025,.83,'MIMIC-IV internal evaluation   /   Patient-level paired differences with 95% bootstrap intervals',fontsize=11,color='#536374')
panels=[(a['within'],'Response contrast error','440 within-patient pairs','MAE difference (mmHg)',1),(a['late'],'Late MAP error','22,789 dose changes','MAE difference (mmHg)',1),(r['matched'],'Recovery ranking','657 matched pairs','Difference (percentage points)',100)]
for j,(ax,(data,head,sub,label,scale)) in enumerate(zip(axes,panels)):
    ax.text(0,1.15,head,transform=ax.transAxes,weight='bold',color='#263f58',size=12)
    ax.text(0,1.04,sub,transform=ax.transAxes,color='#536374',size=10)
    ax.set_ylim(-.55,6.55)
    ax.axvline(0,color='#8c9eaa',lw=1.2,ls='--')
    for i,key in enumerate(['Original','Off','Gate','State','Logistic','GRU','EHR']):
        y=6-i;c={'Original':'#205e94','Off':'#007969','Logistic':'#a34c18'}.get(key,'#687e91')
        if not j:ax.text(-.05,y,names[key],transform=ax.get_yaxis_transform(),ha='right',va='center',color=c,weight='bold' if key in ['Off','Logistic','Original'] else 'normal')
        if key=='Logistic' and j!=2:
            ax.text(.5,y,'Not applicable',ha='center',va='center',transform=ax.get_yaxis_transform(),color='#8995a0',fontsize=9)
            continue
        raw=data['delta'][key] if j==2 else data['differences']['Full'][key]
        v,l,h=[scale*x for x in raw]
        ax.plot([l,h],[y,y],color=c,lw=1.9)
        ax.scatter(v,y,s=50,c=c,edgecolors='white',linewidths=.9,zorder=3)
    ax.grid(axis='x',color='#e3e9ee');ax.set_axisbelow(True);ax.spines[:].set_visible(False)
    ax.set_yticks([]);ax.tick_params(axis='x',colors='#516373',length=0,pad=6)
    ax.set_xlabel(label,color='#43596a',labelpad=8)
fig.text(.025,.043,'Each estimate is the full clock model minus the named comparator. Lower is better for error, higher for recovery ranking.',color='#546a78',size=10)
fig.savefig(H/'clock.png',dpi=135)
fig.savefig(H/'clock.pdf')
