"""Build the replay diagnostic directly from aggregate tables."""
from pathlib import Path
import csv
import matplotlib as mpl
mpl.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
H=Path(__file__).resolve().parent
def rows(name):
    with (H/'bridge'/f'{name}.csv').open(encoding='utf8') as f:return list(csv.DictReader(f))
mpl.rcParams.update({'font.family':'sans-serif','font.sans-serif':['Arial','Helvetica','DejaVu Sans'],'pdf.fonttype':42,'font.size':8,
 'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,'axes.linewidth':.6,
 'xtick.major.width':.6,'xtick.major.size':2.3,'ytick.major.size':0,'xtick.labelsize':7.5,
 'axes.labelsize':7.8,'text.color':'#192c3d','axes.labelcolor':'#192c3d','xtick.color':'#293e4b',
 'ytick.color':'#293e4b','axes.edgecolor':'#8293a0'})
blue='#205F99';red='#BB481B';gray='#bac5cc'
fig=plt.figure(figsize=(7.03,1.47))
for n,(x,title) in enumerate([(0.003,'Historical evidence'),(.356,'Simulated contrast error'),(.72,'Recorded MAP error')]):
    fig.text(x,.915,'ABC'[n]+'   '+title,fontsize=8.8,weight='bold')
def axis(x,width,ylabels,lim,ticks,xlabel):
    a=fig.add_axes([x,.31,width,.43])
    a.set_xlim(*lim);a.set_xticks(ticks)
    a.set_yticks(range(len(ylabels)),ylabels);a.set_ylim(len(ylabels)-.54,-.46)
    a.set_xlabel(xlabel,labelpad=2)
    a.set_axisbelow(True);a.grid(axis='x',lw=.45,color='#dce3e7')
    a.axvline(0,lw=.7,color='#4f606a')
    return a
a=axis(.096,.227,['5 min','Event time','Visible'],(-.015,.56),[0,.2,.4],'Absolute shift (mmHg)')
t={r['design']:float(r['abs_move']) for r in rows('transfer')}
for j,code in enumerate(['dense','pre','visible']):
    low=t[code+'_low'];local=t[code+'_local']
    a.plot([local,low],[j,j],color=gray,lw=1.3)
    a.plot(local,j,'s',ms=4,color=red)
    a.plot(low,j,'o',ms=4.3,color=blue)
def key(ax,names):
    ax.legend([Line2D([],[],ls='',marker=m,color=c,ms=4) for c,m in [(blue,'o'),(red,'s')]],names,
      loc='lower center',bbox_to_anchor=(.43,1.005),ncol=2,frameon=False,fontsize=7.4,
      columnspacing=1.05,handletextpad=.32,handlelength=.7,borderaxespad=0,borderpad=0)
key(a,['Low noise','Local scale'])
b=axis(.464,.215,['Learned','Analytical'],(-.094,.171),[-.08,0,.08,.16],'ΔMAE (mmHg)')
key(b,['Learned shift','Analytic shift'])
for r in rows('swap'):
    if r['design']!='dense_low':continue
    j=int(r['prior_mean']=='kernel');up=r['shift_map']=='learned'
    y=j+(-.145 if up else .145);c=blue if up else red
    b.plot([float(r[k]) for k in ('lo','hi')],[y,y],color=c,lw=1.35,solid_capstyle='butt')
    b.plot(float(r['delta']),y,'o' if up else 's',ms=3.7,color=c)
c=axis(.795,.183,['¼×','1×','4×','16×'],(-.003,.041),[0,.02,.04],'ΔMAE (mmHg)')
c.text(.44,1.08,'Replay strength',ha='center',fontsize=7.6,transform=c.transAxes)
for r in rows('factual'):
    if r['group']!='all' or r['strength']=='-1':continue
    j=['0.25','1','4','16'].index(r['strength'])
    c.plot([float(r[k]) for k in ('lo95','hi95')],[j,j],lw=1.3,color=blue)
    c.plot(float(r['delta']),j,'o',ms=3.6,color=blue)
for ext in ['pdf','png']:fig.savefig(H/('replay.'+ext),dpi=360,facecolor='white')
