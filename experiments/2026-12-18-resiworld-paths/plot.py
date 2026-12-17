"""Recreate the figure from aggregate CSVs. No individual traces or private inputs."""
import csv
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FormatStrFormatter
from matplotlib.lines import Line2D
import numpy as np
H=Path(__file__).resolve().parent
def read(p):
    with (H/p).open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
colors=['#2768A6','#BD7208','#C44735','#85509A']
ink='#192F44'; dim='#506275';blue='#0F4D92';green='#107C73';grey='#B8C3CF'
plt.rcParams.update({'font.family':'sans-serif','font.sans-serif':['Arial','Helvetica','DejaVu Sans'],'font.size':14,'text.color':ink,'axes.labelcolor':ink,'xtick.color':dim,'ytick.color':dim,'axes.spines.right':False,'axes.spines.top':False,'axes.linewidth':1.3,'axes.edgecolor':'#9AA9B5','pdf.fonttype':42,'svg.fonttype':'none'})
fig,ax=plt.subplots(2,2,figsize=(14.7,9.7))
fig.subplots_adjust(left=.087,right=.962,bottom=.116,top=.835,wspace=.255,hspace=.61)
fig.text(.041,.962,'Four response paths before and after redesign',fontsize=23,weight='bold',va='top')
fig.text(.041,.916,'32,768 simulated patients   /   Three dosing plans   /   Eight forecast horizons   /   Three training seeds',fontsize=14,color=dim,va='top')
def title(a,k,s):
    a.text(0,1.06,k+'    '+s,transform=a.transAxes,ha='left',fontsize=17,weight='bold',va='bottom')
curves=read('sim/curves.csv');bd={r['model']:r for r in read('diagnosis/bounds.csv') if r['group']=='all'}
for col,(m,ttl) in enumerate([('replay','Original four paths'),('joint','New paths with both losses')]):
    a=ax[0,col];title(a,'AB'[col],ttl)
    rows=[q for q in curves if q['pair']=='hold-stop' and q['model']==m]
    rows.sort(key=lambda q:int(q['minute']))
    x=[int(q['minute'])/60 for q in rows]
    for k,(c,mark) in enumerate(zip(colors,['o','s','^','D'])):
        a.plot(x,[float(q['path'+str(k)]) for q in rows],color=c,marker=mark,ms=5.5,markeredgewidth=.7,markeredgecolor='white',lw=2.35,label=['Direct','10 min','45 min','90 min'][k])
    a.plot(x,[float(q['truth']) for q in rows],color=ink,ls=(0,(3,2)),lw=2.25,label='Mean truth')
    a.set(xlim=(.4,4.1),ylim=(.0,1.14),xticks=[.5,1,1.5,2,2.5,3,3.5,4])
    a.set_xlabel('Hours after dose change')
    a.set_ylabel('Mean response   (hold − stop)',fontsize=13)
    a.set_axisbelow(True);a.grid(axis='y',lw=.65,color='#E0E7ED')
    if col==0:a.legend(ncol=3,loc='upper left',frameon=False,fontsize=12.5,handlelength=1.9,columnspacing=1.35)
metrics={r['model']:float(r['contrast_mae']) for r in read('sim/metrics.csv') if r['group']=='all' and r['seed']=='ensemble'}
risk={(r['rule'],int(r['target_pct'])):float(r['mae']) for r in read('risk/results/risk.csv') if r['model']=='joint'}
def dot(a,rows,xmin,xmax,ticks,lower):
    a.spines['left'].set_visible(False)
    a.set(xlim=(xmin,xmax),ylim=(len(rows)-.45,-.5),xticks=ticks,yticks=[])
    a.xaxis.set_major_formatter(FormatStrFormatter('%.3f'))
    a.tick_params(axis='x',labelsize=12)
    for j,(label,v,c) in enumerate(rows):
        a.text(.0,j,label,transform=a.get_yaxis_transform(),va='center',fontsize=12.4,weight='bold' if c in (blue,green) else 'normal',color=c if c in (blue,green) else ink)
        a.hlines(j,lower,xmax-(xmax-xmin)*.122,color='#DCE5EC',lw=1.4)
        a.scatter(v,j,s=90,color=c,zorder=2,edgecolors='white',linewidths=.9)
        a.text(1.01,j,f'{v:.4f}',transform=a.get_yaxis_transform(),ha='right',va='center',fontsize=12.5,color=ink,weight='bold' if c in (blue,green) else 'normal')
    a.spines['bottom'].set_bounds(ticks[0],ticks[-1]);a.set_xlabel('Plan contrast MAE   (lower is better)',fontsize=13)
a=ax[1,0];title(a,'C','All plan comparisons')
mnames=[('Original','replay'),('Action GRU','gru'),('No replay, retrained','static'),('No auxiliary losses','base'),('Both losses + replay','joint')]
dot(a,[(lab,metrics[k],blue if k=='joint' else dim) for lab,k in mnames],.1103,.1297,[.117,.120,.123,.126],.117)
a=ax[1,1];title(a,'D','Same predictions, 50% retained')
rules=[('Random','random'),('Small predicted gaps','magnitude'),('Prior disagreement','path_prior'),('Total variance','total'),('Replay disagreement','path_delta')]
dot(a,[(lab,risk[k,50],green if k=='path_delta' else dim) for lab,k in rules],.0868,.124,[.100,.106,.112,.118],.100)
fig.text(.04,.021,'A–B show population means in simulation units. C–D average errors over all three plan pairs. D holds coverage fixed within each setting, pair and horizon.',fontsize=11.9,color=dim)
for f,dpi in [('paths.png',300),('paths.pdf',300),('preview.png',105)]:
    fig.savefig(H/f,dpi=dpi,facecolor='white')
