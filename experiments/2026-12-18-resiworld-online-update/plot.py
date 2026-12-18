"""Plot only group summaries."""
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np,csv
from pathlib import Path
D=Path(__file__).resolve().parent
C={p.stem:list(csv.DictReader(p.open())) for p in (D/'results').glob('*.csv')}
def one(table,**kw):
    x=[r for r in C[table] if all(r[k]==str(v) for k,v in kw.items())]
    assert len(x)==1
    return x[0]
ink='#162f49';steel='#53697d';blue='#2266a0';orange='#b25419';teal='#047c75'
mpl.rcParams.update({'pdf.fonttype':42,'text.color':ink,'axes.edgecolor':'#c2cdd5','axes.labelcolor':steel,
    'xtick.color':steel,'ytick.color':ink,'axes.spines.top':False,'axes.spines.right':False,'font.size':10})
fig=plt.figure(figsize=(13.3,8.2),facecolor='white')
fig.text(.052,.94,'What changes after the first hour of blood pressure observations?',fontsize=17.8,fontweight='bold')
fig.text(.052,.897,'ResiWorld   /   Matched clinical updates and mechanism tests with known ground truth',fontsize=11,color=steel)
axes=[fig.add_axes(q) for q in [[.193,.57,.31,.199],[.645,.57,.305,.199],[.093,.144,.38,.208],[.632,.144,.318,.208]]]
def header(ax,s):
    ax.text(0,1.24,s,fontsize=12.3,fontweight='bold',transform=ax.transAxes)
    ax.tick_params(length=0,pad=5)
    ax.set_axisbelow(True)
def fmt(a):return np.array([float(a[s]) for s in ['estimate','lo95','hi95']])
names=['Frozen ResiWorld','Updated GRU','Updated EHR-WM','Fixed-gain GRU','No path update']
for ix,(site,ax,color) in enumerate(zip(['mimic','eicu'],axes,[blue,orange])):
    header(ax,['A   MIMIC-IV     ·     8,956 events','B   eICU     ·     6,741 events'][ix])
    ax.text(0,1.09,'Lower error with comparator    ←     →    Lower with online ResiWorld',fontsize=8.5,transform=ax.transAxes,color=steel)
    ax.axvline(0,ls='--',lw=1,c=steel);ax.grid(axis='x',color='#e9eef2')
    for i,k in enumerate(['rw','gru_adapt','ehr_adapt','gru_simple','rw_adapt']):
        y,lo,hi=fmt(one(site+'_pairs',group='primary',model='rw_online',ref=k))
        ax.errorbar(y,4-i,xerr=[[y-lo],[hi-y]],fmt='o',color=color,ms=6,lw=1.6,capsize=3)
        ax.annotate(f'{y:+.4f}' if i==4 else f'{y:+.3f}',(hi,4-i),xytext=(6,0),textcoords='offset points',va='center',color=color,fontsize=9.4)
    ax.set(yticks=range(5),yticklabels=names[::-1],ylim=(-.5,4.5),xlim=[(-.065,.305),(-.20,.74)][ix],xlabel='Paired 2–4 h MAP MAE reduction (mmHg)')
for j,(ax,metric,title) in enumerate(zip(axes[2:],['feedback_auc','order_auc_feedback'],['C   Is compensatory feedback present?','D   Which process is slower?'])):
    header(ax,title)
    ax.text(0,1.09,['Simulation with unseen time constants','Simulation with feedback and unseen time constants'][j],fontsize=9.4,transform=ax.transAxes,color=steel)
    ax.grid(axis='y',color='#e9eef2')
    for model,lab,col,mk in [('four_path','Four-path filter',teal,'o'),('gru','GRU',blue,'s'),('causal_transformer','Causal Transformer',orange,'^')]:
        x=[0,30,60]
        y=[fmt(one('sim_metrics',panel='Y',noise='all',model=model,minutes=t,metric=metric))[0] for t in x]
        ax.plot(x,y,marker=mk,color=col,label=lab,lw=2.1,ms=5.5)
        if model=='four_path':
            for a,b in zip(x,y):
                ax.annotate(f'{b:.3f}',(a,b),xytext=(0,7),textcoords='offset points',ha='center',fontsize=9.2,color=teal,fontweight='bold')
    ax.set(xlim=(-6,66),xticks=x,xticklabels=['Origin','30 min','60 min'],ylabel='AUROC',ylim=[(.85,.904),(.66,.73)][j])
fig.legend(*axes[2].get_legend_handles_labels(),loc='lower center',bbox_to_anchor=(.5,.054),ncol=3,frameon=False,fontsize=10)
fig.text(.052,.028,'A–B   Bars show paired 95% intervals. Only MIMIC-IV has chart entry times.     C–D   All methods receive simulated labels. The explicit filter knows the feedback equation.',fontsize=8.8,color=steel)
fig.savefig(D/'online.pdf');fig.savefig(D/'online.png',dpi=210);fig.savefig(D/'preview.png',dpi=103)
