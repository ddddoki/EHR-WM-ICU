"""Replot from the aggregate tables only."""
from pathlib import Path
import csv,numpy as np
import matplotlib as mpl
mpl.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
h=Path(__file__).resolve().parent
r={(z['panel'],z['method'],z['group']):z for z in csv.DictReader((h/'results/extra_effects.csv').open()) if z['ref']=='E'}
r.update({(z['panel'],z['method'],z['group']):z for z in csv.DictReader((h/'results/controls.csv').open()) if z['ref']=='E' and z['method']=='single_l1'})
panels=['confirm','fresh','novel','original','weak','none']
labels=['Held-out C','New A','Previous B','Original','Weak pulse','No pulse']
blue='#005C91';red='#B24822';grey='#56667A';ink='#152F49'
mpl.rcParams.update({'font.family':'sans-serif','font.sans-serif':['Arial','Helvetica','DejaVu Sans'],'font.size':11,
    'text.color':ink,'axes.labelcolor':ink,'xtick.color':grey,'ytick.color':ink,'axes.spines.top':False,
    'axes.spines.right':False,'axes.spines.left':False,'axes.edgecolor':'#C1CDD5','pdf.fonttype':42,'svg.fonttype':'none'})
fig=plt.figure(figsize=(12.2,5.45),facecolor='white')
fig.text(.025,.94,'Adaptive path selection for predicting differences between dose plans',fontsize=16,weight='bold')
fig.text(.025,.882,'Change in plan-contrast MAE relative to original replay (simulation units × 1,000). Positive values indicate lower error.',color=grey,fontsize=11.3)
for j in range(2):
    ax=fig.add_axes([.13+.444*j,.227,.395,.522])
    ax.set_title(['A   Overall gain by supervision','B   Paired training by feedback status'][j],fontsize=12.6,loc='left',weight='bold',pad=28)
    ax.set_ylim(5.48,-.52)
    ax.set_yticks(range(6),labels if j==0 else ['']*6);ax.tick_params(axis='y',length=0,pad=7)
    ax.set_xlim(*[(-1.75,4.42),(-7.2,10.8)][j])
    ax.set_xticks([[-1,0,1,2,3,4],[-6,-4,-2,0,2,4,6,8,10]][j])
    ax.grid(axis='x',lw=.6,color='#DFE5EA',zorder=0)
    ax.axvline(0,color=ink,lw=.9)
    info=[[('projected','all','Single L2',grey,'s'),('single_l1','all','Single L1','#008575','^'),('pair_l1','all','Paired L1',blue,'o')],
          [('pair_l1','linear','No feedback',red,'s'),('pair_l1','feedback','Feedback',blue,'o')]][j]
    for i,p in enumerate(panels):
        if i%2==0:ax.axhspan(i-.48,i+.48,color='#F1F5F9',zorder=-2)
        for n,(k,g,label,col,symbol) in enumerate(info):
            d=r[p,k,g]
            val,lo,hi=[float(d[z])*1e3 for z in ('gain','lo95','hi95')]
            y=i+([-.23,0,.23] if j==0 else [-.165,.165])[n]
            assert lo>ax.get_xlim()[0] and hi<ax.get_xlim()[1]
            ax.plot([lo,hi],[y,y],color=col,lw=1.9,zorder=2)
            ax.scatter(val,y,marker=symbol,color=col,s=38,edgecolor='white',lw=.55,zorder=3)
    ax.legend(handles=[Line2D([0],[0],color=c,marker=s,label=lab,ms=5,lw=1.3) for _,_,lab,c,s in info],ncol=len(info),frameon=False,loc='lower left',bbox_to_anchor=(0,1.015),fontsize=10.6,borderaxespad=0,columnspacing=1.25)
fig.text(.025,.124,'Single uses one observed plan per simulated history. Paired uses two. A was held out for Single L2 and C for Paired L1. Single L1 was exploratory.',size=10.05,color=ink)
fig.text(.025,.069,'Points show three-seed ensemble estimates. Bars give paired 95% intervals conditional on the fitted models. All variants revert to replay with no pulse.',size=10.05,color=grey)
for ext in ['png','pdf']:fig.savefig(h/('routing.'+ext),dpi=300)
fig.savefig(h/'preview.png',dpi=108)
