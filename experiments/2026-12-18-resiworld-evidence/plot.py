"""Read only aggregate results. Reproduce the clinical replay diagnostic."""
from pathlib import Path
import csv
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FormatStrFormatter
H=Path(__file__).resolve().parent
def rows(name):
    with (H/name).open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
paths={r['model']:r for r in rows('metrics/paths.csv') if r['group']=='all'}
effects={r['group']:r for r in rows('metrics/paired.csv') if r['model']=='full' and r['ref']=='full_prior'}
risk={(r['rule'],int(r['target_pct'])):float(r['mae']) for r in rows('risk/results/risk.csv') if r['panel']=='all'}
stress=[r for r in rows('likelihood.csv') if r['group']=='all']
blue='#0F4D92';ink='#182E43';green='#107C73';grey='#526B80';red='#B5432D';pale='#DFE7EC'
plt.rcParams.update({'font.family':'sans-serif','font.sans-serif':['Arial','Helvetica','DejaVu Sans'],'font.size':13,'text.color':ink,'axes.labelcolor':ink,'xtick.color':grey,'ytick.color':grey,'axes.spines.right':False,'axes.spines.top':False,'axes.linewidth':1.2,'axes.edgecolor':'#9AA9B5','pdf.fonttype':42})
fig,axes=plt.subplots(2,2,figsize=(14.4,9.5))
fig.subplots_adjust(top=.836,left=.115,right=.962,bottom=.125,hspace=.68,wspace=.36)
fig.text(.04,.944,'Does replay improve blood pressure forecasts in MIMIC-IV?',weight='bold',fontsize=22)
fig.text(.04,.897,'1,707 patients   /   22,789 forecast origins   /   Recorded doses   /   Mean arterial pressure 2–4 h after titration',color=grey,fontsize=14)
def title(a,t):
    a.text(0,1.09,t,transform=a.transAxes,weight='bold',fontsize=16,va='bottom')
    a.set_axisbelow(True)
a=axes[0,0];title(a,'A    The four paths spread apart')
names=['original','prev','coarse','aligned','noise','full']
labels=['Original','Previous','30 min','Exact time','Local noise','Full replay']
a.barh(np.arange(len(names)),[float(paths[k]['span']) for k in names],height=.59,color=['#A8B8C8','#A8B8C8','#77ABC1','#77ABC1','#77ABC1',blue])
for j,k in enumerate(names):
    v=float(paths[k]['span']);a.text(v+.04,j,f'{v:.3f}',va='center',color=ink,fontsize=12)
a.set(yticks=range(len(names)),yticklabels=labels,xlim=(0,2.73),xlabel='Mean range of four forecasts (mmHg)')
a.tick_params(axis='y',length=0,pad=6);a.invert_yaxis();a.grid(axis='x',color=pale)
a=axes[0,1];title(a,'B    Replay versus the same model’s prior')
a.axvline(0,color=grey,lw=1.1,ls='--')
for j,(name,label) in enumerate([('all','All'),('any_event','Any event'),('multiple','Multiple'),('small','Small'),('large','Large'),('power_q4','Top quartile')]):
    z=effects[name];lo,v,hi=[float(z[m]) for m in ['lo','delta','hi']]
    c=blue if j==0 else red if lo>0 else grey
    a.errorbar(v,j,xerr=[[v-lo],[hi-v]],fmt='o',color=c,ms=7,capsize=4,lw=2)
a.set(yticks=range(6),yticklabels=['All','Any event','Multiple','Small','Large','Top quartile'],ylim=(5.5,-.5),xticks=[0,.005,.010,.015,.020],xlim=(-.002,.0205),xlabel='Change in MAE (mmHg)   ·   Positive is worse')
a.tick_params(axis='y',length=0,pad=5);a.grid(axis='x',color=pale);a.xaxis.set_major_formatter(FormatStrFormatter('%.3f'))
a=axes[1,0];title(a,'C    Amplifying the evidence update')
x=np.arange(len(stress));v=np.array([float(r['vs_prior']) for r in stress])
l=np.array([float(r['lo']) for r in stress]);h=np.array([float(r['hi']) for r in stress])
a.axhline(0,color=grey,ls='--',lw=1.2)
a.errorbar(x,v,yerr=[v-l,h-v],lw=2,fmt='o',color=red,ms=6,capsize=4)
a.scatter(3,v[3],s=95,facecolor=blue,zorder=5)
a.text(3,.006,'Full replay',ha='center',color=blue,fontsize=12)
a.set(xticks=x,xticklabels=[f"{float(r['multiplier']):g}×" for r in stress],xlabel='Log-likelihood multiplier',ylabel='Change in MAE (mmHg)')
a.grid(axis='y',color=pale)
a=axes[1,1];title(a,'D    Which forecasts have lower errors?')
names=['path','prior','map_sd','within','total']
for j,k in enumerate(names):
    u,v=risk[k,50],risk[k,80]
    a.plot([u,v],[j,j],color='#BCCAD2',lw=2,zorder=1)
    a.scatter(u,j,color=blue,s=65,label='50% retained' if j==0 else None,zorder=2)
    a.scatter(v,j,marker='s',color=green,s=54,label='80% retained' if j==0 else None,zorder=2)
a.axvline(8.05546,color=grey,ls='--',lw=1.2)
a.set(yticks=range(5),yticklabels=['Path SD','Prior SD','Past MAP SD','Within-path SD','Total SD'],ylim=(4.5,-1.25),xlim=(6.6,8.155),xlabel='MAE at fixed coverage (mmHg)')
a.tick_params(axis='y',length=0,pad=5)
a.legend(loc='upper left',frameon=False,ncol=2,fontsize=11.4)
a.text(8.04,4,'All',color=grey,ha='right',va='center')
fig.text(.04,.046,'B–C use pointwise 95% intervals. Large denotes an earlier dose change of at least 0.05 μg/kg/min. Top quartile refers to estimated path separation relative to noise.',color=grey,fontsize=11)
fig.text(.04,.022,'D ranks the same forecasts at each origin. Coverage uses equal total weight per patient. SD denotes standard deviation.',color=grey,fontsize=11)
for f,d in [('clinical.png',300),('clinical.pdf',300),('preview.png',103)]:
    fig.savefig(H/f,dpi=d,facecolor='white')
