"""Rebuild the comparison figure and tables using aggregates only."""
from pathlib import Path
import numpy as np,json,csv
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
H=Path(__file__).resolve().parent
r,f,sel=[json.loads((H/(tag+'.json')).read_bytes()) for tag in ['results','sensitivity','selection']]
assert r['epoch']==sel['epoch'] and r['lambda']==sel['lam']
s=r['paired'];a=r['overall']
models=list(a['models'])+['More']
def table(name,headers,rows):
    with (H/name).open('w',encoding='utf8',newline='') as fp:
        w=csv.writer(fp,lineterminator='\n');w.writerow(headers);w.writerows(rows)
def result(m,g):
    return s[g]['models'][m] if m!='More' else f[m][g]['value']
def overall(m):return a['models'][m] if m!='More' else f[m]['global']['models']['Full']
table('scorecard.csv',['model','AUROC','AP','Brier','bias',*s],[[m,*[overall(m)[k] for k in ('auc','ap','brier','bias')],*[result(m,g)[0] for g in s]] for m in models])
table('paired.csv',['cohort','patients','pairs','comparator','rank_minus_comparator','low','high'],[[g,v['patients'],v['pairs'],m,*v['rank_vs'][m]] for g,v in s.items() for m in models[:-1]])
plt.rcParams.update({'font.size':10,'text.color':'#223952','axes.labelcolor':'#223952','axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,'axes.edgecolor':'#b4bdc8','xtick.color':'#3e5362','ytick.color':'#223952','pdf.fonttype':42})
fig,(a1,a2)=plt.subplots(1,2,figsize=(11.6,5.5),sharey=True)
fig.subplots_adjust(left=.22,right=.966,top=.74,bottom=.225,wspace=.17)
fig.text(.033,.91,'Which episode shows better pressure recovery?',fontsize=17,weight='bold')
fig.text(.033,.84,'Each patient contributes equally. Both panels use events more than 4.25 hours apart.',fontsize=11)
keys=['Original75','GRUTree','EHRTree','Previous','Margin','LogRank','Unranked','Rank']
labs=['Original ResiWorld','GRU + update','EHR-WM + update','Previous full model','Logistic regression','Logistic + ranking','Dynamic score','Dynamic + ranking']
for ax,g,title in [(a1,'separate','All nonoverlapping pairs'),(a2,'matched','Matched clinical context')]:
    v=s[g]
    ax.set_title(title,weight='bold',pad=14,fontsize=12)
    ax.set_xlim(69,79);ax.set_xticks([70,72,74,76,78])
    ax.axhspan(6.55,7.45,color='#e6f4f4')
    ax.grid(axis='x',lw=.55,alpha=.4)
    ax.set_yticks(range(8),labs)
    ax.set_ylim(7.6,-.6);ax.tick_params(length=0,pad=6)
    ax.set_xlabel('Within-patient concordance (%)',labelpad=7)
    for j,k in enumerate(keys):
        x=100*result(k,g)[0]
        c='#047769' if j>=6 else '#ad5824' if j>=4 else '#426992'
        ax.plot(x,j,'o',ms=6,color=c)
        ax.text(x+.25,j,f'{x:.2f}',va='center',color=c,fontsize=10)
fig.text(.035,.058,'Left: 362 patients, 2,997 pairs. Right: 188 patients, 657 pairs matched on action, starting MAP, dose and size of reduction.',fontsize=9)
for ext in ('pdf','png'):fig.savefig(H/('rank.'+ext),dpi=150)
