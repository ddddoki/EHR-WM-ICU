"""Regenerate the figure using only aggregate CSV files."""
from pathlib import Path
import csv
import numpy as np
import matplotlib as mpl
mpl.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Patch

folder=Path(__file__).resolve().parent
def read(name):
    with (folder/'results'/name).open(encoding='utf8') as f:return list(csv.DictReader(f))
panels=['novel','original','weak','none']
names=['Unseen times','Original','Weak pulse','No pulse']
eff={(r['panel'],r['ref']):r for r in read('effects.csv') if r['group']=='all' and r['method']=='sparse'}
weights={r['panel']:r for r in read('weights.csv') if r['method']=='sparse' and r['group']=='all' and r['seed']=='pooled'}
navy='#192F43';blue='#15588A';rust='#A54128';grey='#4A6175'
mpl.rcParams.update({'font.family':'sans-serif','font.sans-serif':['Arial','Helvetica','DejaVu Sans'],
    'font.size':11,'text.color':navy,'axes.labelcolor':navy,'xtick.color':grey,'ytick.color':navy,
    'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,
    'axes.edgecolor':'#BAC8D2','pdf.fonttype':42,'svg.fonttype':'none','axes.unicode_minus':True})
fig=plt.figure(figsize=(13.1,5.65),facecolor='white')
a=fig.add_axes([.150,.248,.412,.54])
b=fig.add_axes([.704,.248,.268,.54])
for x,text in [(.031,'A   Does adaptive sparse weighting reduce error?'),(.616,'B   How many paths remain active?')]:
    fig.text(x,.946,text,weight='bold',size=14,va='top')
fig.text(.031,.863,'Relative reduction in contrast MAE vs. each reference',color=grey,fontsize=11)
fig.text(.616,.863,'Share of simulated histories by number of active paths',color=grey,fontsize=11)
refs=['E','pair','dense','global_sparse','shuffled','raw_sparse','GRU']
labels=['Original replay','Direct + 45 min','Adaptive dense','Global sparse','Shuffled update','Sparse, no fit','Action GRU']
cmap=LinearSegmentedColormap.from_list('effect',['#EDAD8C','#FFFDFC','#8CBEDD'])
for j,p in enumerate(panels):
    a.text(j,1.04,names[j],transform=a.get_xaxis_transform(),ha='center',va='center',size=10.2,weight='bold')
    for i,k in enumerate(refs):
        z=eff[p,k]
        num=float(z['gain_pct'])
        color=cmap(.5+np.clip(num,-3,3)/6)
        a.add_patch(mpl.patches.Rectangle((j-.49,i-.485),.98,.97,lw=0,color=color))
        crosses=float(z['lo95'])<=0<=float(z['hi95'])
        s=(f'{num:+.2f}%' if abs(num)>=.005 else '0.00%').replace('-','−')
        a.text(j,i,s+(' *' if crosses else ''),va='center',ha='center',weight='bold' if k=='E' else 'normal',size=11)
a.set_yticks(range(len(labels)),labels);a.tick_params(length=0,pad=11);a.set_xticks([])
a.set_xlim(-.5,3.5);a.set_ylim(6.5,-.5);a.spines['bottom'].set_visible(False)
colors=['#153C65','#3577A7','#83B9CB','#D5E6EB']
b.set_xlim(0,1);b.set_ylim(3.48,-.48);b.set_xticks([0,.25,.5,.75,1.],['0','25','50','75','100%'])
b.set_yticks(range(4),names);b.tick_params(axis='y',length=0,pad=10)
for i,p in enumerate(panels):
    left=0
    for j,col in enumerate(colors):
        share=float(weights[p]['share'+str(j+1)])
        b.barh(i,share,left=left,height=.51,color=col,edgecolor='white',lw=.7)
        if share>=.122:b.text(left+.5*share,i,f'{100*share:.0f}%',va='center',ha='center',color='white' if j<2 else navy,fontsize=10.1,weight='bold')
        left+=share
    assert np.isclose(left,1.)
b.legend(handles=[Patch(facecolor=color,label=str(i+1)) for i,color in enumerate(colors)],ncol=4,
         loc='lower center',bbox_to_anchor=(.5,1.005),frameon=False,handlelength=1,handletextpad=.5,columnspacing=1.8,borderaxespad=0)
fig.text(.031,.14,'Blue favors adaptive sparse weighting. Orange favors the reference. An asterisk marks a paired 95% interval that includes zero.',color=navy,weight='bold',fontsize=10.4)
fig.text(.031,.086,'Unseen times use new drug and physiological time constants. Weak and absent pulses change only the historical dosing challenge.',color=grey,fontsize=10.35)
fig.text(.031,.04,'A uses three-seed ensemble predictions. Intervals condition on fitted models. B counts weights above 10⁻⁷ within each seed and pools histories across seeds.'.replace('10⁻⁷','$10^{-7}$'),color=grey,fontsize=10.25)
for ext in ('pdf','png'):fig.savefig(folder/('adaptive.'+ext),dpi=300)
fig.savefig(folder/'preview.png',dpi=104)
plt.close(fig)
allrows={(r['panel'],r['method'],r['group']):r for r in read('effects.csv') if r['ref']=='E'}
fig=plt.figure(figsize=(12.5,5.1),facecolor='white')
fig.text(.027,.925,'Recovery feedback changes the benefit of adaptive weighting',fontsize=16,weight='bold')
fig.text(.027,.861,'Contrast MAE reduction against the original four-path replay model (%)',color=grey,fontsize=11.7)
for j,gate in enumerate(('sparse','dense')):
    ax=fig.add_axes([.166+.423*j,.215,.37,.526])
    ax.set_title(['A   Sparse weighting','B   Dense weighting'][j],loc='left',fontsize=13,pad=8,weight='bold')
    ax.set_ylim(3.49,-.51);ax.set_xlim(-10.6,7.8)
    ax.set_xticks([-10,-8,-6,-4,-2,0,2,4,6])
    ax.set_yticks(range(4),names if j==0 else ['']*4)
    ax.tick_params(axis='y',length=0,pad=8)
    ax.tick_params(axis='x',length=2.7,labelsize=10)
    ax.axvline(0,color=grey,lw=1,zorder=1)
    for i,p in enumerate(panels):
        if i%2==0: ax.axhspan(i-.47,i+.47,color='#F4F7FA',zorder=-2)
        for cond,off,color,marker in [('linear',-.175,blue,'o'),('feedback',.175,rust,'s')]:
            r=allrows[p,gate,cond]
            v=float(r['gain_pct'])
            y=i+off
            ax.plot([0,v],[y,y],color=color,lw=2.1,solid_capstyle='butt')
            ax.scatter(v,y,color=color,s=34,marker=marker,zorder=4,lw=.4,edgecolor='white')
            ax.text(v+(.38 if v>0 else -.38),y,f'{v:+.2f}'.replace('-','−'),color=color,fontsize=10.2,weight='bold',
                    va='center',ha='left' if v>0 else 'right')
fig.legend(handles=[mpl.lines.Line2D([0],[0],marker=m,lw=2,color=c,label=s) for m,c,s in
                    [('o',blue,'No feedback'),('s',rust,'Feedback')]],loc='upper right',bbox_to_anchor=(.974,.903),ncol=2,frameon=False)
fig.text(.027,.096,'Positive values indicate lower error with adaptive weighting. Negative values indicate lower error with original replay.',size=11,weight='bold')
fig.text(.027,.042,'Each row averages over two noise levels, two challenge timings and two levels of gain variation. Values use the three-seed ensemble.',size=10.4,color=grey)
for ext in ('pdf','png'):fig.savefig(folder/('feedback.'+ext),dpi=300)
fig.savefig(folder/'feedback_preview.png',dpi=100)
