"""Rebuild the aggregate-only clinical comparison figure next to this file."""
from pathlib import Path
import csv
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
H=Path(__file__).resolve().parent
def read(file):
    with (H/file).open(encoding='utf8',newline='') as f:
        return list(csv.DictReader(f))
def get(table,col='delta',factor=1,**key):
    x,=[r for r in table if all(r[k]==v for k,v in key.items())]
    d,l,u=(factor*float(x[k]) for k in (col,'lo','hi'))
    return d,min(l,u),max(l,u)
m=read('metrics/paired.csv');g=read('gate_ceiling.csv')
r=read('risk/paired.csv');b=read('bench/paired.csv');refit=read('width_refit.csv')
blue,teal,orange,grey,ink='#0F4D92','#157B7C','#B64342','#727D8A','#172D42'
mpl.rcParams.update({'font.family':'sans-serif','font.sans-serif':['Arial','Helvetica','DejaVu Sans'],
    'font.size':15,'axes.linewidth':1.3,'axes.spines.top':False,'axes.spines.right':False,
    'axes.spines.left':False,'axes.edgecolor':'#A3AFB8','text.color':ink,'xtick.color':'#4B5C6A',
    'ytick.color':ink,'pdf.fonttype':42,'axes.unicode_minus':True})
fig=plt.figure(figsize=(16.6,9.45),facecolor='white')
fig.text(.02,.948,'ResiWorld   /   What does adaptive replay add?',fontsize=25,weight='bold')
fig.text(.02,.9,'MIMIC-IV     •     1,707 patients     •     22,789 titrations     •     Recorded dose schedules     •     2–4 h mean arterial pressure',color='#4D6171',fontsize=16)
def forest(x,y,title,sub,rows,limits,ticks,dp):
    fig.text(x,y+.28,title,fontsize=18,weight='bold')
    fig.text(x,y+.24,sub,color='#4D6171',fontsize=14)
    ax=fig.add_axes([x+.147,y,.24,.211])
    ax.set_ylim(-.5,len(rows)-.5);ax.set_xlim(*limits)
    ax.set_xticks(ticks)
    ax.xaxis.set_major_formatter(FuncFormatter(lambda z,i:'0' if abs(z)<1.e-7 else f'{z:.{dp}f}'.replace('-','−')))
    ax.grid(axis='x',color='#E4E9EF',lw=.85)
    ax.axvline(0,c='#677587',lw=1.35,ls='--',zorder=2)
    ax.tick_params(axis='y',length=0,pad=11,labelsize=14)
    ax.tick_params(axis='x',labelsize=13,length=3,pad=6)
    ax.set_yticks(range(len(rows)),[v[0] for v in rows[::-1]])
    for j,(_,val,c) in enumerate(rows[::-1]):
        d,l,u=val
        ax.errorbar(d,j,xerr=[[d-l],[u-d]],fmt='o',c=c,elinewidth=2.5,capsize=4,capthick=1.6,
                    markersize=9,markeredgecolor='white',markeredgewidth=1.25,zorder=4)
        ax.text(1.042,j,f'{d:+.4f}'.replace('-','−'),transform=ax.get_yaxis_transform(),
                color=c,va='center',fontsize=14,weight='bold')
def point(model,ref):return get(m,group='all',model=model,ref=ref)
forest(.02,.585,'a   Full model vs. comparators','MAE difference, adaptive minus comparator (mmHg)',[
    (name,point('adaptive',k),blue) for name,k in [('EHR-WM','ehr'),('Action GRU','gru'),
      ('Original ResiWorld','original'),('Previous full model','prev_full'),('Retrained, no replay','prev_fixed')]],
    (-.177,.037),[-.15,-.10,-.05,0],2)
forest(.52,.585,'b   Replay with the same forecast head','MAE difference from no replay (mmHg)',[
    ('Always replay',point('always','prior'),orange),
    ('Signal-based shrinkage',point('physical','prior'),teal),
    ('Adaptive replay',point('adaptive','prior'),blue),
    ('Oracle on/off',get(g,'estimate',-1,group='all',measure='gain_binary_oracle'),grey),
    ('Oracle strength',get(g,'estimate',-1,group='all',measure='gain_scalar_oracle'),grey)],
    (-.010,.0046),[-.009,-.006,-.003,0,.003],3)
def cr(k):return get(r,metric='crps',model='adaptive',ref=k)
forest(.02,.185,'c   Forecast distributions','CRPS difference, full mixture minus comparator (mmHg)',[
    ('Uncalibrated scale',cr('rawvar'),teal),
    ('Previous full model',cr('previous_full'),blue),
    ('No path variance',cr('collapsed'),orange),
    ('Matched moments',cr('moment'),grey),
    ('No path variance¹',get(refit,'value',arm='mixture_minus_collapsed',metric='crps'),grey)],
    (-.010,.005),[-.009,-.006,-.003,0,.003],3)
def sel(c,k):return get(b,coverage_pct=c,comparison='ranking_only',ranker='adaptive_total',ref_ranker=k)
forest(.52,.185,'d   Selecting lower-risk forecasts','Retained MAE difference, total uncertainty minus alternative (mmHg)',[
    ('50%   MAP variability',sel('50','map_sd'),teal),
    ('50%   Path spread',sel('50','adaptive_path'),blue),
    ('50%   No path variance',sel('50','adaptive_no_path'),orange),
    ('80%   MAP variability',sel('80','map_sd'),teal),
    ('80%   No path variance',sel('80','adaptive_no_path'),orange)],
    (-1.01,.14),[-.9,-.6,-.3,0],1)
fig.text(.02,.084,'Negative values favor the first method. Points show patient-weighted differences with paired 95% bootstrap intervals.',fontsize=14)
fig.text(.02,.047,'Oracles use observed outcomes. ¹ Each method refits its scale on development patients. Selection uses the same forecasts for every ranking.',color='#4D6171',fontsize=14)
for file,dpi in [('clinical.pdf',300),('clinical.png',300),('preview.png',92)]:
    fig.savefig(H/file,dpi=dpi,facecolor='white',bbox_inches='tight',pad_inches=.18)
