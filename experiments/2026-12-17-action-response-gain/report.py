from pathlib import Path
import json,csv
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
H=Path(__file__).resolve().parent
a,r,d=[json.loads((H/f'{key}.json').read_text()) for key in ('action','recovery','direction')]
names={'Original':'ResiWorld','Shared':'Shared gain','Difference':'Difference loss','Personal':'Individual gain','Joint':'Joint','GRU':'Action GRU','EHR':'EHR-WM','Logistic':'3-variable logistic'}
with (H/'scorecard.csv').open('w',newline='',encoding='utf-8') as f:
    w=csv.writer(f,lineterminator='\n')
    w.writerow(['model','early_separation','late_separation','early_hold_cost','late_hold_cost','cross_delta_mae','within_delta_mae','early_mae','late_mae','recovery_concordance','recovery_auroc','recovery_ap','recovery_brier'])
    for key,name in names.items():
        vals=[a[group][prop][key][0] for prop in ['separation','hold_cost'] for group in ['stable_early','late']]+[a[g]['models'][key][0] for g in ['cross','within','stable_early','late']] if key!='Logistic' else ['']*8
        w.writerow([name,*vals,r['matched']['models'][key][0],*[r['overall']['models'][key][m] for m in ['auc','ap','brier']]])
fig,axes=plt.subplots(1,3,figsize=(12,5.15))
fig.subplots_adjust(top=.68,bottom=.20,left=.155,right=.98,wspace=.26)
fig.text(.025,.91,'Larger forecast differences did not improve recovery ranking',fontsize=17,weight='bold',color='#173048')
fig.text(.025,.835,'MIMIC-IV internal evaluation   /   Patient-level estimates with 95% bootstrap intervals',fontsize=11,color='#536374')
panels=[(a['late']['separation'],'Forecast separation','22,789 dose changes','Absolute difference (mmHg)',(.13,.51)),(a['within']['models'],'Response contrast error','440 within-patient pairs','MAE (mmHg)',(7.35,10.65)),(r['matched']['models'],'Recovery ranking','657 matched pairs','Correctly ordered pairs',(.595,.84))]
for j,(ax,(data,head,sub,label,lim)) in enumerate(zip(axes,panels)):
    ax.text(0,1.151,head,transform=ax.transAxes,weight='bold',color='#263f58',size=12)
    ax.text(0,1.05,sub,transform=ax.transAxes,color='#536374',size=10)
    ax.set_xlim(*lim);ax.set_ylim(-.6,7.6)
    for i,(k,name) in enumerate(names.items()):
        y=7-i;c={'Joint':'#00796d','Original':'#2e588a','Logistic':'#ae5919'}.get(k,'#687e90')
        if not j:ax.text(-.06,y,name,transform=ax.get_yaxis_transform(),ha='right',va='center',weight='bold' if k in ['Joint','Logistic','Original'] else 'normal',color=c)
        if k not in data:
            ax.text(.5,y,'Not applicable',ha='center',va='center',transform=ax.get_yaxis_transform(),color='#8a969f',fontsize=9)
            continue
        v,l,h=data[k]
        if k=='Joint':ax.axhspan(y-.42,y+.42,color='#e5f6f2',zorder=-1)
        ax.plot([l,h],[y,y],color=c,lw=1.8)
        ax.scatter(v,y,s=45,c=c,edgecolors='white',linewidths=.9,zorder=3)
    if j==2:ax.xaxis.set_major_formatter(PercentFormatter(1,0))
    ax.grid(axis='x',color='#e3e9ee');ax.set_axisbelow(True);ax.spines[:].set_visible(False)
    ax.set_yticks([]);ax.tick_params(axis='x',colors='#516373',length=0,pad=6)
    ax.set_xlabel(label,color='#43596a',labelpad=8)
fig.text(.025,.027,'Separation compares two simulated plans. Contrast error and recovery ranking use observed outcomes.',color='#546a78',size=10)
fig.savefig(H/'action_gain.png',dpi=146)
fig.savefig(H/'action_gain.pdf')
