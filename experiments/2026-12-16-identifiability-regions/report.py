"""Recreate the tables and figure from the aggregate output files."""
from pathlib import Path
import json, csv
from collections import Counter
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np
root=Path(__file__).resolve().parent
keys='n dt cv sd proxy'.split()
def read(name):
    data=json.loads((root/(name+'.json')).read_bytes())
    return {tuple(r[k] for k in keys):r for r in data['cells']}
a,b,c=map(read,('screen','replicate','contrast'))
assert len(a)==486 and a.keys()==b.keys()==c.keys()
def eligible(k):return k[0]>0 and k[-1]>0
def region(k):
    return a[k]['region'] if a[k]['region']==b[k]['region'] else '?'
def strict(k):return a[k]['strict'] and b[k]['strict']
cases=sorted(k for k in a if eligible(k) and region(k)=='II')
print(Counter(region(k) for k in a if eligible(k)), 'strict',sum(map(strict,cases)))
assert all(abs(x[k]['acc'][0]-.5)<1e-9 for x in (a,b) for k in a if not eligible(k))
assert all(abs(x[k]['benefit'][0])<1e-9 for x in (a,b) for k in a if not k[0])
assert all(c[k]['region']=='II' for k in cases)
assert all(max(m[2] for m in c[k]['per_plan'])<=.20 for k in cases)
for m in ['withdraw','taper','restore']:
    print(m,sum(max(x[k][m][2] for x in [a,b])<=.2 for k in cases))
contrasts=['contrast','withdrawal_vs_taper','withdrawal_vs_restore','taper_vs_restore']
for m in contrasts:
    print(m,sum(c[k][m][2]<=.20 for k in cases))
def save(name,fields,rows):
    with (root/name).open('w',newline='',encoding='utf8') as f:
        w=csv.writer(f,lineterminator='\n')
        w.writerow(fields)
        w.writerows(rows)
metrics=['acc','realized','error','benefit','gain','withdraw','taper','restore']
def line(k):
    return [*k,region(k),strict(k),*[v for x,mets in [(b,metrics),(c,contrasts)] for m in mets for v in x[k][m]]]
save('region-II.csv',keys+['region','strict']+[m+t for m in metrics+contrasts for t in ['','_lo','_hi']],map(line,cases))
ns=[1,2,4,8,16]
def first(k,e):
    return next((n for n in ns if min(x[(n,*k)]['benefit'][1] for x in (a,b))>e),'not reached')
save('history.csv',keys[1:]+['first_above_5pct','first_above_20pct'],
    [[*k,first(k,.05),first(k,.20)] for k in sorted({t[1:] for t in a if eligible(t)})])
plt.rcParams.update({'font.size':10,'font.family':'DejaVu Sans','text.color':'#1e3344','axes.labelcolor':'#1e3344',
    'xtick.color':'#405464','ytick.color':'#405464','axes.edgecolor':'#b4c4d0','axes.spines.right':False,
    'axes.spines.top':False,'pdf.fonttype':42})
fig=plt.figure(figsize=(12,6.6))
gs=fig.add_gridspec(1,2,width_ratios=[1.08,1],left=.085,right=.97,bottom=.23,top=.76,wspace=.32)
fig.text(.041,.917,'When does patient history improve forecasts?',weight='bold',size=19)
fig.text(.041,.86,'Two-stage simulation   /   Known prior   /   24,576 simulated patients for screening and 32,768 for replication',size=11,color='#556778')
ax=fig.add_subplot(gs[0])
colors={'I':'#436b9a','II':'#ce621e','III':'#753e68','-':'#e6edf0','?':'#c0ccd3'}
rows=[(cv,sd,dt) for cv in [.05,.15,.35] for sd in [.05,.2,.6] for dt in [15,30,60]]
for y,(cv,sd,dt) in enumerate(rows):
    for x,n in enumerate(ns):
        k=(n,dt,cv,sd,.2)
        ax.add_patch(plt.Rectangle((x-.49,y-.47),.98,.94,color=colors[region(k)],lw=0))
        if strict(k):ax.plot(x,y,'o',ms=4,color='white')
ax.set(xlim=(-.5,4.5),ylim=(26.5,-.5),xticks=range(5),xticklabels=ns,
       yticks=np.arange(1,27,3),yticklabels=['%d%%    %.2f'%(cv*100,sd) for cv,sd,dt in rows if dt==30])
ax.set_title('a   Replicated regions at signal strength 0.2',loc='left',fontweight='bold',size=12,pad=15)
ax.text(-.026,1.008,'CV     SD',ha='right',transform=ax.transAxes,fontsize=9)
ax.tick_params(length=0,pad=6)
for i in range(3,27,3):ax.axhline(i-.5,color='white',lw=2.7 if i%9==0 else 1.3)
ax.set_xlabel('Prior perturbations',labelpad=8)
for spine in ax.spines.values():spine.set_visible(False)
ax.legend(handles=[Patch(color=colors[k],label=l) for k,l in zip(colors,['I','II','III','Other','Discordant'])],loc='upper left',bbox_to_anchor=(-.07,-.16),frameon=False,ncol=5,columnspacing=1,handlelength=1.1,handletextpad=.5)
ax2=fig.add_subplot(gs[1])
col=['#4265a4','#14807b','#bd521a']
example=[b[n,30,.15,.6,.2] for n in ns]
for m,label,color in zip(['acc','error','benefit'],['Assignment accuracy','Relative RMSE','RMSE reduction vs. population'],col):
    values=100*np.asarray([r[m] for r in example])
    ax2.plot(range(5),values[:,0],marker='o',lw=2.2,label=label,c=color)
    ax2.fill_between(range(5),values[:,1],values[:,2],color=color,alpha=.25)
    ax2.text(4.13,values[-1,0],f'{values[-1,0]:.1f}%',color=color,va='center',weight='bold')
ax2.axvspan(-.35,1.4,color='#fcebdc',zorder=-3)
ax2.text(.5,75,'Region II',ha='center',color=col[2],weight='bold')
ax2.set(xticks=range(5),xticklabels=ns,xlim=(-.35,4.87),ylim=(-2,80),yticks=range(0,81,20),yticklabels=[str(i)+'%' for i in range(0,81,20)])
ax2.set_xlabel('Prior perturbations',labelpad=8)
ax2.grid(axis='y',color='#dbe1e4',lw=.7)
ax2.set_axisbelow(True)
ax2.set_title('b   Replication at 15% CV, SD 0.6, 30 min',loc='left',fontweight='bold',size=12,pad=15)
ax2.legend(loc='upper center',bbox_to_anchor=(.5,-.16),ncol=2,frameon=False,fontsize=9,columnspacing=1.1)
fig.text(.041,.03,'Each CV / noise SD block shows 15, 30 and 60 min sampling (top to bottom). White dots mark stricter Region II criteria. Intervals are pointwise.',size=9)
for ext in ['png','pdf']:fig.savefig(root/('regions.'+ext),dpi=200)
