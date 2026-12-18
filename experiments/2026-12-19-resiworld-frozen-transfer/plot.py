"""Rebuild the overview from published aggregates only."""
import csv
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path
D=Path(__file__).resolve().parent
def get(name,**sel):
    with (D/'results'/(name+'.csv')).open(encoding='utf8') as f:
        rows=[r for r in csv.DictReader(f) if all(r[k]==v for k,v in sel.items())]
    assert len(rows)==1,sel
    return rows[0]
def pick(a,*cols):return [float(a[c]) for c in cols]
navy='#17324D';blue='#186B9E';teal='#007D72';rust='#BD5A20';gray='#647A8B'
mpl.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'text.color':navy,
    'axes.labelcolor':navy,'ytick.color':navy,'xtick.color':navy,'axes.edgecolor':'#D7E1E8',
    'axes.spines.right':False,'axes.spines.top':False,'pdf.fonttype':42})
fig=plt.figure(figsize=(12.5,6.35))
fig.text(.04,.927,'Frozen ResiWorld on ICU records and simulated dose plans',fontsize=19,weight='bold')
fig.text(.04,.870,'A',color=teal,weight='bold',size=14)
fig.text(.068,.870,'Clinical MAP error at 50% coverage',size=13,weight='bold')
fig.text(.04,.818,'Error reduction vs. the best tested GRU or EHR-WM (mmHg)',color=gray,size=10)
fig.text(.566,.870,'B',color=teal,weight='bold',size=14)
fig.text(.594,.870,'Response to changes in drug sensitivity',size=13,weight='bold')
fig.text(.566,.818,'Mean absolute difference between simulated dose plans (mmHg)',color=gray,size=10)
a=fig.add_axes([.169,.253,.331,.476])
a.spines['left'].set_visible(False); a.tick_params(axis='y',length=0,pad=8)
a.axvline(0,color=gray,lw=1.1,ls=(0,(3,3)))
for y,name in [(3.6,'mimic'),(1.,'eicu')]:
    a.text(-.412,y+.62,'MIMIC-IV' if name=='mimic' else 'eICU',weight='bold',size=11)
    for dy,comp,color in [(0,'strongest_external',teal),(-.92,'same_cases_full_score',blue)]:
        rec=get(name+'_clinical_summary',comparison=comp,coverage='50')
        v,lo,hi=pick(rec,'gain','lo95','hi95')
        a.errorbar(v,y+dy,xerr=[[v-lo],[hi-v]],fmt='o',ms=7,capsize=4,color=color,lw=2)
        a.text(v,y+dy+.21,f'{v:+.3f}',ha='center',color=color,weight='bold',fontsize=10)
a.set(ylim=(-.45,4.66),xlim=(-.24,.9),yticks=[3.6,2.68,1,.08],
      yticklabels=['Own selections','Same cases']*2,xticks=[-.2,0,.2,.4,.6,.8])
a.set_xlabel('Positive values favor ResiWorld',labelpad=8)
b=fig.add_axes([.597,.253,.362,.476])
q=['feedback_half','feedback','feedback_double']
v=np.array([pick(get('population_check',scenario=s,model='rw_online'),
    'mean_abs_target','mean_abs_prediction') for s in q])
b.grid(axis='y',c='#ECF0F3',zorder=0)
for y,c,label,marker in zip(v.T,[rust,teal],['Simulated truth','ResiWorld'],['s','o']):
    b.plot(range(3),y,c=c,marker=marker,ms=7,lw=2.4,label=label,zorder=4)
    for x,s in enumerate(y):
        dy=.12 if c==rust else -.21
        b.text(x,s+dy,f'{s:.2f}',color=c,weight='bold',ha='center')
b.set(xticks=range(3),xticklabels=['0.5×','1×','2×'],ylim=(0,2.45),xlim=(-.27,2.26))
b.set_xlabel('Simulated drug gain with compensatory feedback',labelpad=8)
b.legend(loc='upper left',frameon=False,fontsize=10)
fig.add_artist(plt.Line2D([.04,.96],[.125,.125],transform=fig.transFigure,color='#DEE7ED',lw=1))
fig.text(.04,.08,'A   Paired 95% intervals use patient clusters in MIMIC-IV and hospital clusters in eICU. Same cases use ResiWorld’s ranking.',fontsize=9.7)
fig.text(.04,.040,'B   All three plan pairs and five horizons share a first-hour prefix. Simulated differences are not observed patient outcomes.',fontsize=9.7)
for ext in ['png','pdf']:fig.savefig(D/('frozen.'+ext),dpi=220,facecolor='white')
