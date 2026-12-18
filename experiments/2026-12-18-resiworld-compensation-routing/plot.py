"""Forest plot drawn solely from published aggregate tables and conditional intervals."""
import csv,numpy as np
from pathlib import Path
import matplotlib as mpl
mpl.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
root=Path(__file__).resolve().parent
D={(r['panel'],r['method'],r['group']):r for r in csv.DictReader((root/'results/final_effects.csv').open()) if r['ref']=='E'}
blue='#006797';amber='#B3511B';grey='#5C6A7D';ink='#132E44'
mpl.rcParams.update({'font.family':'sans-serif','font.sans-serif':['Arial','Helvetica','DejaVu Sans'],'font.size':11,
    'text.color':ink,'axes.labelcolor':ink,'xtick.color':grey,'ytick.color':ink,'axes.spines.top':False,
    'axes.spines.right':False,'axes.spines.left':False,'axes.edgecolor':'#C1CDD5','pdf.fonttype':42})
fig=plt.figure(figsize=(12.1,5.8),facecolor='white')
fig.text(.024,.933,'Does adaptive routing preserve the gain under compensation?',size=16,weight='bold')
fig.text(.024,.88,'Reduction in dose-plan contrast MAE versus unmodified replay (simulation units × 1,000). Positive values indicate lower error.',size=11.3,color=grey)
keys=[('single_l1','Previous single-plan model',grey,'s'),('aware','Two experts',amber,'^'),('factual','Joint history and response gate',blue,'o')]
fig.legend(handles=[Line2D([0],[0],color=c,marker=s,label=lab,ms=5,lw=1.45) for _,lab,c,s in keys],
    ncol=3,frameon=False,loc='lower left',bbox_to_anchor=(.017,.788),fontsize=11,borderaxespad=0,columnspacing=2.4)
panels=['Y','R','D','X','original']
labs=['New timescales Y','Original grid R','Development D','Stress test X','Legacy sample']
ends=np.array([[float(D[p,k,g][a])*1000 for a in ('lo95','hi95')] for p in panels for k,_,_,_ in keys for g in ['feedback','linear']])
ll=np.floor(ends.min()-.1);rr=np.ceil(ends.max()+.1)
for j,g in enumerate(['feedback','linear']):
    ax=fig.add_axes([.165+j*.416,.211,.385,.508])
    ax.set_title(['A   Compensatory feedback','B   No feedback'][j],loc='left',fontsize=12.6,weight='bold',pad=10)
    ax.set_xlim(ll,rr);ax.set_xticks(np.arange(np.ceil(ll/2)*2,rr+.01,2))
    ax.set_ylim(4.48,-.52);ax.set_yticks(range(5),labs if not j else ['']*5)
    ax.tick_params(axis='y',length=0,pad=7)
    ax.axhspan(-.52,1.48,color='#EDF5F9',zorder=-1)
    ax.grid(axis='x',color='#DBE3E9',lw=.65,zorder=0);ax.axvline(0,color=ink,lw=1.)
    for i,p in enumerate(panels):
        for t,(k,_,c,s) in enumerate(keys):
            row=D[p,k,g]
            a,b,d=[float(row[m])*1000 for m in ['lo95','hi95','gain']]
            y=i+(t-1)*.23
            ax.plot([a,b],[y,y],color=c,lw=2.05,zorder=2)
            ax.scatter(d,y,color=c,s=39,marker=s,edgecolor='white',lw=.45,zorder=3)
fig.text(.024,.108,'Blue shading marks the two independent follow-up panels (16,384 histories each). Earlier panels informed the follow-up design.',size=10.3)
fig.text(.024,.052,'Points show the three-seed ensemble. Paired 95% intervals condition on the fitted models and use independent histories within simulator strata.',size=10.1,color=grey)
for ext in ['png','pdf']:fig.savefig(root/('feedback.'+ext),dpi=300)
fig.savefig(root/'preview.png',dpi=104)
