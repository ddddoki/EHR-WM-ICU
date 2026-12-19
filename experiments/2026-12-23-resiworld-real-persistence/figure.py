"""Draw the fixed paired comparisons entirely from aggregate tables."""
import csv
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter

D=Path(__file__).resolve().parent
def rows(name):
    with (D/'results'/f'{name}.csv').open(encoding='utf-8-sig') as f:
        return {(r['site'],r.get('group','diff'),r['reference']):r for r in csv.DictReader(f)
                if r['test']=='hold' and r['model']=='FF' and r['reference'] in ['SS','DD']}
data=rows('comparisons');data.update(rows('interaction'))
plt.rcParams.update({'font.family':'sans-serif','font.sans-serif':['Arial','Helvetica','DejaVu Sans'],
    'text.color':'#172A40','axes.labelcolor':'#172A40','xtick.color':'#263746',
    'font.size':15,'pdf.fonttype':42,'svg.fonttype':'none','axes.linewidth':1.5,
    'axes.spines.right':False,'axes.spines.top':False,'axes.spines.left':False})
fig,axes=plt.subplots(1,2,figsize=(14.3,4.6),gridspec_kw={'width_ratios':[1,1]})
colors=['#0F4D92','#B64342']
marks=['o','s']
for ix,(ax,site,title) in enumerate(zip(axes,['mimic','eicu'],['MIMIC-IV','eICU'])):
    ax.set_title('('+('a' if ix==0 else 'b')+')  '+title,loc='left',fontsize=17,fontweight='bold',pad=10)
    ax.set_axisbelow(True)
    ax.grid(axis='x',color='#E3E8ED',linewidth=.85)
    ax.axvline(0,ls=(0,(3,3)),color='#607282',linewidth=1.4)
    ax.axhline(1.02,color='#C5D0D9',linewidth=1)
    for m,(key,y) in enumerate(zip(['high','low','diff'],[3.2,1.8,.25])):
        for k,ref in enumerate(['SS','DD']):
            d=data[site,key,ref]
            g,l,h=[float(d[v]) for v in ['gain','lower','upper']]
            row=y+.25-.50*k
            ax.errorbar(g,row,xerr=[[g-l],[h-g]],fmt=marks[k],color=colors[k],markersize=8,elinewidth=2.1,
                capsize=4,capthick=1.55,markeredgewidth=1.5,markerfacecolor='white' if k else colors[k],zorder=5)
            ax.text(1.03,row,f'{g:+.3f}'.replace('-','−'),transform=ax.get_yaxis_transform(),ha='left',va='center',
                color=colors[k],fontsize=13.5)
        label='High' if m==0 else ('Low' if m==1 else 'High − low')
        if m<2:
            ax.text(-.045,y+.14,label+' repeatability',transform=ax.get_yaxis_transform(),va='center',ha='right',fontsize=14)
            ax.text(-.045,y-.20,d['patients']+' patients',transform=ax.get_yaxis_transform(),va='center',ha='right',color='#526575',fontsize=12)
        else:ax.text(-.045,y,label,transform=ax.get_yaxis_transform(),va='center',ha='right',fontsize=14)
    ax.set_xlim(-.065,.085);ax.set_ylim(-.5,3.95)
    ax.set_xticks([-.06,-.03,0,.03,.06])
    ax.xaxis.set_major_formatter(FuncFormatter(lambda a,_:'0' if a==0 else f'{a:.2f}'.replace('-','−')))
    ax.tick_params(axis='x',labelsize=13,length=4,pad=5)
    ax.spines['bottom'].set_color('#8292A0')
    ax.set_yticks([])
proxies=[Line2D([0],[0],color=colors[k],lw=2.1,marker=marks[k],ms=8,mew=1.5,
            mfc='white' if k else colors[k]) for k in (0,1)]
fig.legend(proxies,['One vs. four drug timescales','Two vs. four drug timescales'],
    loc='upper center',frameon=False,ncol=2,bbox_to_anchor=(.5,1.005),fontsize=15)
fig.supxlabel('2–4 h MAP error reduction with four drug timescales (mmHg, 95% CI)',fontsize=15.5,y=.023)
fig.tight_layout(rect=[0,.0,1,.92],pad=1.05,w_pad=2.3)
for suffix in ('pdf','png'):
    fig.savefig(D/'results'/('repeatability.'+suffix),facecolor='white',dpi=350,bbox_inches='tight',pad_inches=.08)
if '--preview' in __import__('sys').argv:fig.savefig(D/'private'/'preview.png',facecolor='white',dpi=96,bbox_inches='tight',pad_inches=.08)
