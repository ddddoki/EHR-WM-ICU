"""Clinical comparisons made from aggregate data only."""
import csv,sys
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
D=Path(__file__).resolve().parent
R=D/'results'
def rows(name):
    with (R/f'{name}.csv').open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
clin={(x['site'],x['model']):float(x['mae']) for x in rows('clinical_mae') if x['group']=='all' and x['task']=='hold'}
paths={(x['site'],x['model']):float(x['weighted_sd']) for x in rows('path_spread') if x['group']=='on' and x['plan']=='stop'}
ink='#182E44';muted='#52687E';col=['#0F4D92','#B64342']
plt.rcParams.update({'font.family':'sans-serif','font.sans-serif':['Arial','Helvetica','DejaVu Sans'],
                     'font.size':14,'pdf.fonttype':42,'text.color':ink,'axes.labelcolor':ink})
fig=plt.figure(figsize=(14.7,5.8))
ax=fig.add_axes([.015,.07,.97,.91]);ax.set_xlim(0,1);ax.set_ylim(-1.45,10.1);ax.axis('off')
def txt(x,y,s,sz=13,c=ink,b=False,align='left'):
    ax.text(x,y,s,ha=align,va='center',color=c,fontsize=sz,fontweight='bold' if b else 'normal')
def line(x0,x1,y,cc='#D5DFE7',lw=.9):
    ax.plot([x0,x1],[y,y],lw=lw,color=cc)
label=[('A','Fixed single'),('B','Fixed pair'),('C','Fixed four'),('D','Learned pair'),('E','Learned four'),('F','Continuous prior'),('H','Previous final model'),('SC','Single + calibration')]
txt(.003,9.45,'Model',16,b=True)
txt(.264,9.45,'a   Path disagreement',16,b=True)
txt(.675,9.45,'b   Clinical MAP error',16,b=True)
txt(.264,8.79,'Stop vs. hold, weighted SD (mmHg)',12.2,muted)
txt(.675,8.79,'2–4 h, MAE (mmHg)  ↓',12.2,muted)
ax.axhspan(3.21,4.13,color='#E5F3F2',zorder=-1)
line(.003,.994,8.33,ink,1.1);line(.003,.994,2.21);line(.003,.994,-.18,ink,1.1)
for j,(code,desc) in enumerate(label):
    y=7.67-j-(.38 if j>=6 else 0)
    txt(.005,y,code,14,b=True);txt(.049,y,desc,13,b=(code=='E'))
    for k,site in enumerate(['mimic','eicu']):
        dy=y+.192-.384*k
        if code in 'ABCDEF':
            v=paths[site,code];left=.267;right=left+.242*v/.25
            line(left,right,dy,col[k],2.4)
            ax.scatter([right],[dy],s=32,c=col[k],marker=['o','s'][k],zorder=5)
            txt(.565,dy,f'{v:.3f}',11.8,col[k],align='right')
        if code=='H':txt(.565,dy,f'{paths[site,code]:.3f}',11.8,col[k],align='right')
        v=clin[site,code]
        x=.675+.22*(v-7.55)/.20
        ax.scatter([x],[dy],s=55,c=col[k],marker=['o','s'][k],zorder=3)
        txt(.993,dy,f'{v:.4f}',12,col[k],code in ('SC','E'),align='right')
txt(.267,1.29,'Outside plotted range',11.5,muted)
txt(.267,.29,'Not evaluated',11.5,muted)
for a in [0,.05,.10,.15,.20,.25]:
    x=.267+.242*a/.25
    ax.plot([x,x],[2.23,8.3],color='#D5DFE7',lw=.8,zorder=0)
    txt(x,-.58,f'{a:.2f}',11.3,muted,align='center')
for v in [7.55,7.60,7.65,7.70,7.75]:
    x=.675+.22*(v-7.55)/.20
    ax.plot([x,x],[-.15,8.3],color='#D5DFE7',lw=.8,zorder=0)
    txt(x,-.58,f'{v:.2f}',11.3,muted,align='center')
handles=[Line2D([0],[0],ls='none',marker=m,ms=8,color=c) for c,m in zip(col,['o','s'])]
fig.legend(handles,['MIMIC-IV','eICU'],loc='lower center',ncol=2,frameon=False,
           bbox_to_anchor=(.52,.007),fontsize=14,handletextpad=.22)
for ext in ['png','pdf']:fig.savefig(R/('clinical_comparison.'+ext),dpi=320,facecolor='white',bbox_inches='tight',pad_inches=.09)
if '--preview' in sys.argv:fig.savefig(D/'private'/'preview.png',dpi=87,facecolor='white',bbox_inches='tight',pad_inches=.09)
