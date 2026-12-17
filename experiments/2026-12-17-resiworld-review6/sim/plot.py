"""Analytical figure from the aggregate tables only."""
from pathlib import Path
import numpy as np,pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
H=Path(__file__).resolve().parent
src=pd.read_csv(H/'percell.csv');info=pd.read_csv(H/'info.csv')
D=src[(src.seed=='ensemble')&(src.model=='replay')&(src.cell<=15)]
g=info[(info.sd==.6)&(info.extra.isin(['pressure','plus_d']))]
fig,ax=plt.subplots(1,3,figsize=(13.25,4.22))
plt.rcParams.update({'font.family':'sans-serif','font.sans-serif':['Arial','Helvetica','DejaVu Sans'],'svg.fonttype':'none'})
fig.subplots_adjust(left=.058,right=.989,bottom=.235,top=.79,wspace=.296)
blue,red,ink='#175594','#AC4828','#192E43'
def header(a,t,s):
    a.text(0,1.19,t,transform=a.transAxes,fontsize=13,fontweight='bold',color=ink,va='bottom')
    a.text(0,1.065,s,transform=a.transAxes,fontsize=10.25,color='#465766',va='bottom')
    a.spines[['top','right']].set_visible(False);a.spines[['left','bottom']].set_color('#8C9AA8')
    a.tick_params(colors='#354854',labelsize=10);a.grid(axis='y',color='#E4E9ED',lw=.9);a.set_axisbelow(True)
a=ax[0];header(a,'A   Forecasts and plan contrasts','ResiWorld  •  15 simulation settings')
s=D.sort_values(['cv','contrast'])
for i,(_,row) in enumerate(s.iterrows()):a.plot([i,i],[100*row.trajectory,100*row.contrast],color='#BAC7D0',lw=1.7)
a.scatter(range(15),s.trajectory*100,marker='o',s=32,facecolor=blue,zorder=3)
a.scatter(range(15),s.contrast*100,marker='D',s=27,facecolor=red,zorder=3)
a.axhline(20,ls='--',color=ink,lw=1);a.axvline(7.5,ls=':',color='#8998A5')
a.set_xticks([3.5,11],['Gain CV 5%','Gain CV 15%']);a.set_ylim(10,26);a.set_yticks([10,15,20,25])
a.set_ylabel('Relative RMSE (%)',color=ink,fontsize=11)
a.legend(handles=[Line2D([],[],marker=m,ls='',color=c,label=l) for m,c,l in [('o',blue,'Trajectory'),('D',red,'Plan contrast')]],loc='upper left',frameon=False,fontsize=10,handlelength=.8)
for a,title,desc,key,lim in [(ax[1],'B   Mechanism assignment','Linear cascade  •  Ideal observer','assignment',(45,92)),(ax[2],'C   Mechanism assignment','With compensation  •  Ideal observer','assignment',(45,92))]:
    header(a,title,desc)
    h=g[g.pair=='linear30'] if a is ax[1] else g[(g.pair=='10-45')&(g.k==4)]
    for name,c,m in [('pressure',blue,'o'),('plus_d',red,'D')]:
        z=h[h.extra==name].groupby('histories')[key].mean()*100
        a.plot(np.arange(len(z)),z,lw=2.2,marker=m,color=c,ms=5.8)
        for i in [0,4]:
            offset=3.25 if c==red else (-6.7 if a is ax[2] and i==4 else -3.25)
            a.text(i+(0.1 if i==0 else -.07),z.iloc[i]+offset,f'{z.iloc[i]:.1f}%',color=c,va='center',ha='left' if i==0 else 'right',fontsize=10)
    a.set_xticks(np.arange(5),['1','2','4','8','16']);a.set_xlim(-.25,4.25);a.set_ylim(*lim)
    a.set_yticks([50,60,70,80,90]);a.set_ylabel('Bayes accuracy (%)',fontsize=11,color=ink);a.set_xlabel('Prior perturbations',fontsize=11,color=ink)
fig.legend(handles=[Line2D([],[],marker=m,color=c,lw=2,label=l) for m,c,l in [('o',blue,'Pressure histories only'),('D',red,'Same histories + one drug-effect measurement')]],bbox_to_anchor=(.665,.00),loc='lower center',frameon=False,ncol=2,fontsize=10.5)
fig.text(.059,.044,'Dashed line marks 20% relative error.',color='#465766',fontsize=10)
for ext,dpi in [('png',300),('svg',150)]:fig.savefig(H/f'simulation.{ext}',dpi=dpi,bbox_inches='tight',pad_inches=.11)
