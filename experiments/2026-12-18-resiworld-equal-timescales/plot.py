"""Figure from aggregate data only. No torch or private cache needed."""
from pathlib import Path
import csv
import matplotlib as mpl
mpl.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
import numpy as np
h=Path(__file__).resolve().parent
def read(file):
    with (h/'results'/file).open(encoding='utf8') as f:
        return {(r['model'],r.get('group',r.get('contrast'))):r for r in csv.DictReader(f)}
m=read('effects.csv')
t=read('interaction.csv')
models=['A','S10','B','S90','average_1','D0_10','D0_45','D','C','D10_90','D45_90','average_2']
labels=['Direct','10','45','90','Single-scale mean','Direct + 10','Direct + 45','Direct + 90','10 + 45','10 + 90','45 + 90','Two-scale mean']
ys=[0,1,2,3,4,5.65,6.65,7.65,8.65,9.65,10.65,11.65]
navy='#152F49';blue='#115A97';rust='#B54D25';grey='#465C71'
mpl.rcParams.update({'font.family':'sans-serif','font.sans-serif':['Arial','Helvetica','DejaVu Sans'],
    'font.size':11,'text.color':navy,'axes.labelcolor':navy,'xtick.color':grey,'ytick.color':navy,
    'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,
    'axes.edgecolor':'#BAC8D2','pdf.fonttype':42,'svg.fonttype':'none','axes.unicode_minus':True})
fig=plt.figure(figsize=(13.3,6.97),facecolor='white')
a=fig.add_axes([.140,.182,.205,.646]); b=fig.add_axes([.387,.182,.305,.646]);c=fig.add_axes([.738,.182,.236,.646])
cols=['linear_quiet','linear_noisy','feedback_quiet','feedback_noisy']
cmap=LinearSegmentedColormap.from_list('g',['#E5A081','#F2C0AB','#FDFCF8','#C2DDF0','#78B1D8'])
for ax in [a,b,c]:
    ax.set_ylim(12.26,-.63);ax.set_yticks([])
    ax.axhline(4.825,color='#B7C7D3',lw=.85,clip_on=False)
    if ax!=b:
        ax.grid(axis='x',color='#E1E8ED',lw=.6,zorder=0)
        ax.axvline(0,color='#435D70',lw=1.1,zorder=1)
        ax.tick_params(length=3.3,labelsize=10)
        for v in [4,11.65]:ax.axhspan(v-.48,v+.48,color='#EAF1F5',zorder=-2)
def mark(ax,x,y,color,marker,mean):
    p,lo,hi=[float(x[j])*1000 for j in ('gain_E','low95','high95')]
    ax.plot([lo,hi],[y,y],lw=1.65,color=color,solid_capstyle='round',zorder=3)
    ax.scatter([p],[y],s=(41 if mean else 27),marker=marker,color=color,lw=.45,edgecolors='white',zorder=4)
a.set_xlim(-.21,3.50);a.set_xticks([0,1,2,3]);c.set_xlim(-3.1,3.1);c.set_xticks([-3,-2,-1,0,1,2,3])
b.set_xlim(-.5,3.5);b.axis('off')
for i,(k,y) in enumerate(zip(models,ys)):
    mean=k.startswith('average')
    a.text(-.055,y,labels[i],transform=a.get_yaxis_transform(),ha='right',va='center',weight='bold' if mean else 'normal',fontsize=10.3)
    mark(a,m[k,'all'],y,blue,'D' if mean else 'o',mean)
    for j,g in enumerate(cols):
        value=1000*float(m[k,g]['gain_E'])
        fill=cmap(.5+np.clip(value,-2.2,2.2)/4.4)
        b.add_patch(mpl.patches.Rectangle((j-.49,y-.477),.98,.954,color=fill,lw=0))
        s=f'{value:+.2f}'.replace('-','−') if abs(value)>=.005 else '0.00'
        b.text(j,y,s,ha='center',va='center',fontsize=10.35,weight='bold' if mean else 'normal')
    mark(c,t[k,'feedback_minus_linear'],y-.165,blue,'o',mean)
    mark(c,t[k,'quiet_minus_noisy'],y+.165,rust,'s',mean)
for x,txt in [(.026,'A   Overall advantage'),(.387,'B   Advantage by condition'),(.738,'C   Interaction effects')]:
    fig.text(x,.947,txt,weight='bold',fontsize=14,va='top')
fig.text(.026,.852,'Drug times (min)',weight='bold',fontsize=10.6)
fig.text(.242,.852,'All conditions',ha='center',fontsize=10.6,color=grey)
for x,txt in [(.5,'No feedback'),(2.5,'Feedback')]:
    b.text(x,1.083,txt,transform=b.get_xaxis_transform(),ha='center',va='bottom',weight='bold',fontsize=11)
    b.plot([x-.93,x+.93],[1.067]*2,color='#99AFBC',transform=b.get_xaxis_transform(),clip_on=False,lw=.9)
for j in range(4):
    b.text(j,1.018,['Low noise','High noise'][j%2],transform=b.get_xaxis_transform(),ha='center',va='bottom',fontsize=10,color=grey)
c.legend(handles=[Line2D([0],[0],marker=ma,color=col,lw=1.45,label=lab) for ma,col,lab in [('o',blue,'Feedback minus no feedback'),('s',rust,'Low noise minus high noise')]],loc='lower left',bbox_to_anchor=(0,1.005),borderaxespad=0,frameon=False,fontsize=10.2,labelspacing=.28)
a.set_xlabel('MAE difference  ($×10^{-3}$)',fontsize=10.4)
c.set_xlabel('Change in MAE difference  ($×10^{-3}$)',fontsize=10.4)
b.text(.5,-.084,'MAE difference  ($×10^{-3}$)',transform=b.transAxes,ha='center',va='center',fontsize=10.4)
fig.text(.026,.064,'A–B   Positive values favor four scales.   C   Positive values indicate a larger advantage with feedback or with lower noise.',fontsize=10.6,weight='bold')
fig.text(.026,.027,'Paired 95% intervals cover sampling of simulated histories at fixed checkpoints. Means average errors across configurations. All models use four independent heads.',fontsize=10.05,color=grey)
for ext in ['png','pdf']:fig.savefig(h/('timescales.'+ext),dpi=300,facecolor='white')
if __name__=='__main__':fig.savefig(h/'preview.png',dpi=104,facecolor='white')
