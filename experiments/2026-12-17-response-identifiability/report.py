from pathlib import Path
import json,csv
import matplotlib.pyplot as plt
import numpy as np
H=Path(__file__).resolve().parent
def get(name):return json.loads((H/(name+'.json')).read_text())
a,t,r,g,b=get('audit'),get('timing'),get('repeat'),get('random_gain'),get('blind')
navy='#1b3649';blue='#2c699a';teal='#007969';rust='#aa4a29';grey='#526879'
fig,axes=plt.subplots(1,3,figsize=(13.2,4.9))
fig.subplots_adjust(left=.063,bottom=.235,right=.985,top=.71,wspace=.36)
fig.text(.025,.90,'What the dose record can tell us about blood pressure',size=18,weight='bold',color=navy)
fig.text(.025,.823,'MIMIC-IV   /   6,484 early observations in 1,410 patients   /   95% patient bootstrap intervals',size=11,color=grey)
for ax,head in zip(axes,['A   Pre-dose MAP discrepancy','B   Observed response variability','C   Injected individual sensitivity']):
    ax.set_title(head,pad=14,color=navy,fontsize=11,weight='bold',loc='left')
    ax.spines[:].set_visible(False);ax.tick_params(length=0,labelcolor=grey,labelsize=10,pad=6)
    ax.axhline(0,lw=.9,c='#8898a6')
    ax.yaxis.grid(True,color='#e1e7ec');ax.set_axisbelow(True)
def point(ax,x,v,c):
    a,l,h=v
    ax.plot([x,x],[l,h],lw=2.1,color=c)
    ax.scatter(x,a,color=c,s=58,edgecolors='white',linewidths=.8,zorder=4)
ax=axes[0]
for j,k in enumerate(['up','down']):
    v=t[k]['values']['hidden'];point(ax,j,v,[rust,teal][j])
    ax.text(j,v[2]+.34,f'{v[0]:+.2f}',ha='center',color=navy,weight='bold')
ax.set(xlim=(-.52,1.52),ylim=(-6.8,4.3),xticks=[0,1],xticklabels=['Increase\n556 events','Reduce or stop\n907 events'],ylabel='Late entry minus visible MAP (mmHg)')
ax=axes[1]
for j,k in enumerate(['repeat','within']):
    v=a[k]['values']['abs_response_delta'];point(ax,j,v,[blue,teal][j])
    ax.text(j,v[2]+.32,f'{v[0]:.2f}',ha='center',color=navy,weight='bold')
ax.set(xlim=(-.5,1.5),ylim=(0,11.7),xticks=[0,1],xticklabels=['Similar dose change\n373 pairs','Different change\n440 pairs'],ylabel='Absolute response difference (mmHg)')
ax=axes[2]
avg=t['random_scale']['values']['abs_u'][0]
point(ax,0,r['prior']['values']['slope_gain'],navy)
for j,key in enumerate(['1','2','4','8'],1):
    for k,v in enumerate(g[key]):point(ax,j+.19*(k-1),v,[blue,teal,rust][k])
ax.set(xlim=(-.4,4.6),ylim=(-.028,.24),xticks=range(5),xticklabels=['0']+[f'{i*avg:.2f}' for i in [1,2,4,8]],ylabel='MAE reduction (mmHg)',xlabel='Mean injected magnitude (mmHg)')
fig.text(.025,.045,'A   Events with delayed entries only.      B   Same-patient pairs.      C   Three simulated assignments on the original residuals. Zero is the observed data.',size=9.5,color=grey)
fig.savefig(H/'diagnostics.png',dpi=145);fig.savefig(H/'diagnostics.pdf')
with open(H/'summary.csv','w',encoding='utf8',newline='') as f:
    w=csv.writer(f,lineterminator='\n');w.writerow(['subset','observations_or_pairs','patients','measure','value','lower95','upper95'])
    for k,v in a.items():
        if k=='support':continue
        for m,z in v['values'].items():w.writerow([k,v['n'],v['patients'],m,*z])
    for k in ['any','up','down']:
        for m,z in t[k]['values'].items():w.writerow(['preaction_'+k,t[k]['n'],t[k]['patients'],m,*z])
    for k,v in r.items():
        for m,z in v['values'].items():w.writerow(['slope_'+k,v['n'],v['patients'],m,*z])
