import csv,json
from pathlib import Path
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
h=Path(__file__).resolve().parent
r=json.loads((h/'results.json').read_text())
q=json.loads((h/'sensitivity.json').read_text())
p=r['paired']['matched']
with (h/'scorecard.csv').open('w',newline='',encoding='utf8') as f:
    tab=csv.writer(f,lineterminator='\n')
    tab.writerow(['model','analysis','matched','delta_four_minus_model','lo','hi','AUROC','AP','Brier'])
    for k,v in p['models'].items():
        z=r['overall']['models'][k]
        tab.writerow([k,'main',v[0],*p['delta'][k],z['auc'],z['ap'],z['brier']])
    for k in ['equal_raw','equal_four','pure_four','pure_direct']:
        for pair,v in q['checks'].items():
            a,b=pair.split('_vs_')
            if k in [a,b]:
                z=q['overall'][k]
                tab.writerow([k,'posthoc',v['model' if k==a else 'control'],'','','',z['auc'],z['ap'],z['brier']])
                break
fig,ax=plt.subplots(figsize=(8.3,3.8))
fig.subplots_adjust(left=.31,bottom=.21,top=.79,right=.88)
fig.text(.04,.90,'Can dose correction change within-patient ranking?',color='#182f46',weight='bold',size=15)
fig.text(.04,.825,'188 patients   /   657 matched pairs   /   95% patient bootstrap intervals',size=10,color='#556575')
for i,(key,label) in enumerate([('Logistic','Three-variable logistic'),('raw','Longitudinal, unadjusted'),('four','Four-path correction'),('direct','Direct-path correction'),('Original75','Original ResiWorld')]):
    y=4-i;v,l,u=p['models'][key];col='#087468' if key=='four' else '#355680' if key=='Logistic' else '#6d7e91'
    ax.plot([l,u],[y,y],color=col,lw=2)
    ax.scatter(v,y,color=col,s=56,edgecolor='white',zorder=3)
    ax.text(-.035,y,label,ha='right',va='center',transform=ax.get_yaxis_transform(),color=col,weight='bold' if key=='four' else 'normal')
    ax.text(1.03,y,f'{v:.2%}',va='center',transform=ax.get_yaxis_transform(),color=col,weight='bold')
ax.set(ylim=(-.55,4.55),xlim=(.63,.81),yticks=[],xticks=[.64,.68,.72,.76,.80],xlabel='Correct ordering within the same patient')
ax.xaxis.set_major_formatter(PercentFormatter(1,0))
ax.set_axisbelow(True);ax.grid(axis='x',color='#e1e7ed');ax.spines[:].set_visible(False)
ax.tick_params(colors='#546478',length=0,pad=5)
fig.savefig(h/'matched.png',dpi=175)
