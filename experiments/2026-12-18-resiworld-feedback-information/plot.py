"""Rebuild the figure using the aggregate results only."""
from pathlib import Path
import csv
import numpy as np
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
D=Path(__file__).resolve().parent
ink='#172F47';gray='#4D6377';aqua='#007974';plum='#8954A1';gold='#bf5a1a';blue='#245fa5'
mpl.rcParams.update({'pdf.fonttype':42,'font.size':10,'text.color':ink,'axes.labelcolor':ink,
                     'xtick.color':gray,'ytick.color':ink,'axes.edgecolor':'#becbd4','axes.titleweight':'bold',
                     'font.family':'DejaVu Sans','axes.spines.top':False,'axes.spines.right':False})
def one(name,**kw):
    with (D/'results'/(name+'.csv')).open() as f:
        q=[r for r in csv.DictReader(f) if all(r[k]==str(v) for k,v in kw.items())]
        assert len(q)==1,(name,kw)
    return q[0]
def key(ax,items,y=1.045):
    ax.legend([Line2D([],[],ls='none',marker=m,color=c,ms=6) for n,m,c in items],
              [n for n,m,c in items],ncol=len(items),frameon=False,loc='lower left',
              handletextpad=.2,columnspacing=1.3,borderaxespad=0,bbox_to_anchor=(-.02,y),fontsize=9)
def label(ax,letter,title):
    ax.text(0,1.28,letter+'   '+title,transform=ax.transAxes,ha='left',fontsize=12.4,fontweight='bold')
    ax.set_axisbelow(True);ax.tick_params(length=0,pad=6)
def dot(ax,row,j,color,shape,digits,scale=1):
    mean,lo,hi=[scale*float(row[k]) for k in ['estimate','lo95','hi95']]
    ax.errorbar(mean,j,xerr=[[mean-lo],[hi-mean]],fmt=shape,color=color,ms=6,capsize=2.5,lw=1.6)
    ax.annotate(f'{mean:.{digits}f}',(hi,j),xytext=(6,0),textcoords='offset points',va='center',fontsize=9.1,color=color)
fig=plt.figure(figsize=(13.3,8.15),facecolor='white')
fig.text(.06,.947,'Where is the compensatory signal lost?',fontsize=19.5,fontweight='bold')
fig.text(.06,.902,'ResiWorld   /   Paired simulations, clinical history probes and retrospective MAP updates',fontsize=11,color=gray)
axs=[fig.add_axes(box) for box in [(.105,.572,.326,.21),(.637,.572,.325,.21),(.153,.142,.278,.211),(.637,.142,.325,.211)]]
a,b,c,d=axs
label(a,'A','Feedback discrimination in simulation')
kk=[('Known hold','o',aqua),('Last value','s',gold),('Likelihood¹','D',plum)]
key(a,kk)
for (name,m,color),ref,metric in zip(kk,['known_hold','last_true','known_hold'],['auc','auc','likelihood_auc']):
    x=[0.,.5,1.]
    y=[float(one('sim',setting='training_mask',noise_or_multiplier=j,reference=ref)[metric]) for j in x]
    a.plot(x,y,color=color,marker=m,ms=6,lw=2)
    a.text(1.05,y[-1]+(.018 if ref=='known_hold' else -.012),f'{y[-1]:.3f}',va='center',color=color,fontsize=9.5)
a.set(xlim=(-.06,1.29),ylim=(.46,1.03),xticks=x,xticklabels=['0','0.5×','1×'],yticks=[.5,.6,.7,.8,.9,1.],
      ylabel='AUROC',xlabel='Noise relative to the clinical fluctuation scale')
a.axhline(.5,ls=':',color=gray,xmax=.804);a.grid(axis='y',color='#e6ecee')
label(b,'B','History predicts little of the proxy')
kk=[('Original proxy','o',aqua),('Fixed noise scale','s',gold)]
key(b,kk)
for j,k in enumerate(['process','both4','both24','state24']):
    for z,(l,m,col) in enumerate(kk):
        row=one('ridge',target=['proxy','fixed'][z],model=k)
        dot(b,row,3-j+.13-.26*z,col,m,1,100.)
b.set(yticks=range(4),yticklabels=['24 h + state','24 h + replay','4 h history','Recording + noise'],
      xlim=(0,10.6),ylim=(-.45,3.45),xlabel='Held-out proxy R² (%)   ·   MIMIC-IV')
kk=[('MIMIC-IV','o',blue),('eICU','s',gold)]
label(c,'C','Path spread and gate movement')
key(c,kk)
c.set_xscale('log')
for j,k in enumerate(['spread','bound','open_move','joint_move']):
    for z,(l,m,col) in enumerate(kk):
        row=one(['mimic','eicu'][z]+'_ranges',group='all',variable=k)
        dot(c,row,3-j+.14-.28*z,col,m,3 if j else 2)
c.set(yticks=range(4),yticklabels=['Actual shift','Shift with r = 1','Gate bound','Path range'],ylim=(-.47,3.49),
      xlim=(.002,7.8),xticks=[.01,.1,1],xticklabels=['0.01','0.1','1'],xlabel='MAP difference (mmHg, log scale)')
c.minorticks_off()
label(d,'D','Updates after first-hour observations')
key(d,kk)
for j,k in enumerate(['first_hour_path','level','level_then_path']):
    for z,(l,m,col) in enumerate(kk):
        row=one(['mimic','eicu'][z]+'_update',group='any',model=k,ref='full')
        dot(d,row,2-j+.12-.24*z,col,m,3)
d.set(yticks=range(3),yticklabels=['Level then path','Level only','Path only'],xlim=(0,1.),ylim=(-.45,2.45),
      xlabel='Reduction in 2–4 h MAP MAE (mmHg)')
for ax in [b,c,d]:ax.grid(axis='x',color='#e6ecee')
fig.text(.058,.039,'¹ Simulator likelihood given the true maintenance reference.   Bars show paired 95% intervals.   Panel D uses recorded first-hour MAP and dosing.',fontsize=9,color=gray)
fig.savefig(D/'signal.pdf');fig.savefig(D/'signal.png',dpi=220);fig.savefig(D/'preview.png',dpi=102)
