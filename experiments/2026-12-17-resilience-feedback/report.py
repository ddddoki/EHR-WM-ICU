"""Run beside aggregate JSON files, without individual-level records."""
from pathlib import Path
import csv,json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
D=Path(__file__).resolve().parent
def get(n):return json.loads((D/(n+'.json')).read_bytes())
def table(file,header,rows):
    with (D/file).open('w',encoding='utf8',newline='') as f:
        w=csv.writer(f,lineterminator='\n');w.writerow(header);w.writerows(rows)
def paired(x,y,keys):
    a,b=get(x)['cells'],get(y)['cells']
    assert len(a)==len(b)
    for u,v in zip(a,b):
        assert all(u[k]==v[k] for k in keys)
        yield u,v
p=[(a,b) for a,b in paired('discovery','replication','n dt cv sd proxy'.split()) if a['n'] and a['proxy']]
primary=[b for a,b in p if a['II'] and b['II']]
s=list(paired('sensitivity1','sensitivity2','drug_fast slow cv k T'.split()))
print(len(p),len(primary),sum(a['strict'] and b['strict'] for a,b in p))
print(len(s),*[sum(a[k] and b[k] for a,b in s) for k in ('II','allplans')])
sel=[b for a,b in s if all(d['allplans'] and d['mixed'] for d in (a,b))]
checks=get('withdrawal')
assert len(sel)==len(checks)==7
fields='drug_fast slow cv k T'.split()
for c,v in zip(checks,sel):assert c['case']==[v[k] for k in fields]
table('withdrawal.csv',fields+['assignment','personalization','parameter_ratio','peak','fraction','time','area','trajectory','hit_rate','auc','time_recovered','time_unrecovered'],
 [[*u['case'],*[v[m][0] for m in ('acc','benefit','parameter')],*[v['plans'][0][m][0] for m in ['peak','fraction','time','area','trajectory']],u['rate'],u['auc'],u['time_hit'][0],u['time_censored'][0]] for u,v in zip(checks,sel)])
clin=get('clinical')
models=['GRU','EHR','Original','NoFeedback','Comp']
table('clinical.csv',['endpoint','patients','events',*models,'Comp-Original','lo','hi'],[[k,v['patients'],v['events'],*[v[m]['score'] for m in models],*v['Comp']['vs']['Original']] for k,v in clin.items() if isinstance(v,dict)])
rows=[]
for protocol in ['syn','matched']:
    z=[get(protocol+str(j)) for j in [1203,1204,1205]]
    for m in models:
        arr=np.array([k['metrics'][m] for k in z])
        assert arr.shape==(3,10,4,5) and np.isfinite(arr).all()
        for region,sl in [('main',slice(0,3)),('exploratory',slice(3,10))]:
            for i,plan in enumerate(['withdraw','taper','restore','pooled']):
                rows.append([protocol,region,m,plan,*arr[:,sl,i].mean((0,1))])
table('sim_models.csv',['protocol','set','model','plan','trajectory','peak','fraction','time','area'],rows)
plt.rcParams.update({'font.size':10,'text.color':'#19354b','axes.labelcolor':'#19354b','axes.spines.right':False,'axes.spines.top':False,'axes.edgecolor':'#adbdc5','xtick.color':'#365267','ytick.color':'#365267','pdf.fonttype':42})
fig,(a,b)=plt.subplots(1,2,figsize=(12,5.5))
fig.subplots_adjust(left=.14,right=.96,bottom=.23,top=.76,wspace=.53)
fig.text(.034,.915,'What can we predict about recovery after a dose reduction?',size=18,weight='bold')
fig.text(.034,.85,'A  /  Noiseless simulated outcomes, posterior estimates                 B  /  MIMIC-IV, 1,002 patients with an early MAP decline',size=10.4)
for ax in (a,b):ax.set_axisbelow(True);ax.grid(axis='x',color='#e3eaee');ax.tick_params(length=0,pad=7)
a.set_title('Half-recovery time error',loc='left',pad=14,weight='bold')
a.axvline(30,c='#c05426',ls='--',lw=1.4)
for j,k in enumerate(['time','time_hit']):
    y=np.arange(7)+(j-.5)*.23
    x,l,h=np.array([c[k] for c in checks]).T
    a.errorbar(x,y,xerr=[x-l,h-x],fmt='o' if j==0 else 'D',ms=6,c=['#406b9b','#c05426'][j],label=['All cases','Reached half recovery'][j])
a.set_yticks(range(7),['Case '+str(j+1) for j in range(7)])
a.invert_yaxis();a.set_xlabel('Mean absolute error (min)');a.set_xlim(0,62)
a.legend(loc='lower left',bbox_to_anchor=(-.2,-.32),frameon=False,ncol=2,fontsize=9)
b.set_title('Brier score for half recovery',loc='left',pad=14,weight='bold')
b.axvline(0,c='#334b61',lw=1)
for j,k in enumerate(['GRU','EHR','NoFeedback','Comp']):
    x,l,h=clin['drop_brier'][k]['vs']['Original']
    col='#147d73' if h<0 else '#b94326' if l>0 else '#667582'
    b.errorbar(x,j,xerr=[[x-l],[h-x]],c=col,fmt='o',ms=6,capsize=4)
b.set_yticks(range(4),['GRU','EHR-WM','Without feedback','With feedback'])
b.invert_yaxis();b.set_ylim(3.5,-.5);b.set_xticks([-.008,-.004,0,.004]);b.set_xlabel('Difference from ResiWorld (lower is better)')
fig.text(.584,.088,'Intervals from 2,500 paired patient bootstraps.',size=9)
fig.text(.034,.025,'A shows the seven exploratory settings. The dashed line marks 30 min. B uses the same uncertainty scale across models.',color='#526a78',size=9)
for ext in ['png','pdf']:fig.savefig(D/('recovery.'+ext),dpi=150)
