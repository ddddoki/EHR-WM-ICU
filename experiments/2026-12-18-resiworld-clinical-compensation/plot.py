"""Reproduce paired intervals from the two aggregate result files."""
from pathlib import Path
import csv, numpy as np
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
H=Path(__file__).resolve().parent
def read(name):
    with (H/'results'/(name+'_pairs.csv')).open() as f:
        return {(r['group'],r['ref'].lower()):r for r in csv.DictReader(f) if r.get('window','late')=='late'}
data=[read('internal'),read('external')]
blue='#00659A';red='#B65519';ink='#132E44';muted='#536779'
plt.rcParams.update({'font.family':'sans-serif','font.sans-serif':['Arial','Helvetica','DejaVu Sans'],'font.size':11,
 'text.color':ink,'axes.labelcolor':ink,'xtick.color':muted,'ytick.color':ink,'axes.spines.top':False,
 'axes.spines.right':False,'axes.spines.left':False,'axes.edgecolor':'#C1CDD5','pdf.fonttype':42})
fig=plt.figure(figsize=(12,5.55),facecolor='white')
fig.text(.027,.925,'Does the compensation score improve MAP forecasts?',size=17,weight='bold')
fig.text(.027,.864,'Paired reduction in 2–4 h MAP error (mmHg). Positive values favor the joint gate. The two panels use different scales.',size=11.4,color=muted)
fig.legend(handles=[Line2D([0],[0],color=c,marker=s,label=l,ms=6,lw=1.65) for l,c,s in [
    ('MIMIC-IV   ·   1,707 patients',blue,'o'),('eICU   ·   709 patients across 49 hospitals',red,'s')]],
    frameon=False,ncol=2,loc='lower left',bbox_to_anchor=(.018,.757),fontsize=11.2,columnspacing=2.7)
for j in (0,1):
    ax=fig.add_axes([.157+.487*j,.22,.324,.468])
    if j==0:
        rows=[('all','ehr','EHR-WM'),('all','gru','Action GRU'),('all','original','Original ResiWorld'),('all','full','Full replay'),('all','fixed','No replay (refit)')]
        ax.set_xlim(-.16,.36);ax.set_xticks([-.1,0,.1,.2,.3])
    else:
        rows=[(g,'no_score',l) for g,l in [('all','All titrations'),('reduced','Dose reduction'),('stopped','NE withdrawal'),('history','Prior titration'),('none','No eligible history')]]
        ax.set_xlim(-.00087,.00126);ax.set_xticks([-.0008,-.0004,0,.0004,.0008,.0012],['−0.0008','−0.0004','0','0.0004','0.0008','0.0012'])
    ax.set_title(['A   Joint gate vs. each comparator','B   Added value of the score'][j],loc='left',weight='bold',pad=12,fontsize=12.6)
    ax.set_ylim(4.48,-.52);ax.set_yticks(range(5),[v[2] for v in rows])
    ax.tick_params(axis='y',length=0,pad=7);ax.tick_params(axis='x',labelsize=10)
    ax.grid(axis='x',color='#D8E0E7',lw=.65,zorder=0);ax.axvline(0,color=ink,lw=.9)
    for i,(group,ref,label) in enumerate(rows):
        if i%2==0:ax.axhspan(i-.49,i+.49,color='#F1F6F9',zorder=-2)
        for n,(clr,marker,lo,hi) in enumerate([(blue,'o','lo95','hi95'),(red,'s','site_lo','site_hi')]):
            r=data[n][group,ref];y=i+[-.15,.15][n]
            v,l,u=[float(r[z]) for z in ['estimate',lo,hi]]
            assert ax.get_xlim()[0]<l<=u<ax.get_xlim()[1]
            ax.plot([l,u],[y,y],lw=1.8,color=clr,zorder=2)
            ax.scatter(v,y,marker=marker,s=39,color=clr,edgecolor='white',lw=.5,zorder=3)
fig.text(.027,.104,'Panel B compares the joint gate with a retrained gate of the same size that omits the score and its interactions.',size=10.6)
fig.text(.027,.049,'Bars show paired 95% intervals from 5,000 resamples of patients (MIMIC-IV) or hospitals (eICU). Subgroups overlap. NE = norepinephrine.',size=10.1,color=muted)
for ext in ('png','pdf'):fig.savefig(H/('clinical.'+ext),dpi=300)
fig.savefig(H/'preview.png',dpi=105)
