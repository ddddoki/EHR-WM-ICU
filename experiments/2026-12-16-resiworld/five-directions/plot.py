from pathlib import Path
import numpy as np, matplotlib as mpl, matplotlib.pyplot as plt,json
from matplotlib.colors import LinearSegmentedColormap
H=Path(__file__).resolve().parent
def read(x):return json.loads((H/(x+'.json')).read_text())
z=read('scores');p=read('phase');u=read('selector')
mpl.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,'axes.spines.bottom':False,'text.color':'#122b43','axes.labelcolor':'#29425A','xtick.color':'#354e65','ytick.color':'#354e65','pdf.fonttype':42})
navy='#13436B';teal='#00877B';amber='#C25021';gray='#6A7D90'
fig,ax=plt.subplots(2,2,figsize=(12,8.25))
fig.subplots_adjust(top=.835,left=.10,right=.963,bottom=.128,hspace=.64,wspace=.36)
fig.text(.043,.935,'ResiWorld    /    Mechanism identification and forecast reliability',fontsize=18,fontweight='bold')
fig.text(.044,.892,'Controlled simulations    •    MIMIC-IV internal evaluation    •    Frozen transfer to eICU',color=gray,fontsize=11)
for a in ax.flat:
    a.tick_params(length=0,pad=6);a.set_axisbelow(True);a.grid(axis='y',c='#e9edf2')
def title(a,t):a.set_title(t,loc='left',fontsize=12,fontweight='bold',pad=13)
a=ax[0,0]; title(a,'A    Mechanism AUROC at 30 min sampling')
cmap=LinearSegmentedColormap.from_list('tone',['#eff5f6','#76cdc3','#035357'])
v=np.array([r['auc'] for r in p if r['interval']==30]).reshape(5,5)
a.grid(False);a.imshow(v,vmin=.5,vmax=1,cmap=cmap,origin='lower',aspect='auto')
for (i,j),q in np.ndenumerate(v):a.text(j,i,f'{q:.2f}',ha='center',va='center',color='white' if q>.81 else navy)
a.set_xticks(range(5),['0.02','0.05','0.10','0.20','0.40']);a.set_yticks(range(5),['0','0.10','0.25','0.50','1.00'])
a.set_xlabel('Noise SD of intermediate measurement');a.set_ylabel('Signal strength')
a=ax[0,1];title(a,'B    Selective mechanism classification')
for k,l,c in [('raw','Original confidence',navy),('selector','Learned selector',amber)]:
    v=u[k]['coverage'];a.plot([float(x)*100 for x in v],[100*q['matched_error'] for q in v.values()],color=c,label=l,marker='o',lw=2)
a.set_xlabel('Retained ordinary simulations (%)');a.set_ylabel('Classification error (%)');a.legend(frameon=False,loc='upper left')
a=ax[1,0];title(a,'C    Four-hour MAP error at equal coverage')
for k,l,c in [('between','Between paths',amber),('ensemble','Across seeds',gray),('within','Within paths',teal),('total','Total',navy)]:
    r=z['selective']['4.0'];x=r[k]
    a.plot([float(i)*100 for i in x]+[100],[q['matched'] for q in x.values()]+[r['mae']],color=c,label=l,marker='o',ls='--' if k=='total' else '-',lw=1.9)
a.set_ylim(5.9,8.45);a.set_ylabel('MAP MAE (mmHg)');a.set_xlabel('Retained MIMIC-IV observations (%)');a.legend(frameon=False,fontsize=8,ncol=4,loc='lower center',columnspacing=1.15,handlelength=1.3)
a=ax[1,1];title(a,'D    Transfer of one MIMIC-IV threshold')
r=[z['selective']['4.0']]+[z[k]['transfer']['4.0'] for k in ['eicu','prefix','absolute']]
x=np.arange(4);a.bar(x-.18,[v['mae'] for v in r],.36,color='#c0ceda',label='All observations')
bars=a.bar(x+.18,[v['total']['0.5']['mae'] for v in r],.36,color=teal,label='Retained')
a.bar_label(bars,labels=[f"{100*v['total']['0.5']['kept']:.1f}%" for v in r],fontsize=9,padding=3)
a.set_xticks(x,['MIMIC-IV','eICU\noriginal','eICU\ntruncated','eICU\nconverted']);a.set_ylim(0,12.5);a.set_ylabel('4 h MAP MAE (mmHg)');a.legend(ncol=2,loc='upper left',frameon=False)
fig.text(.044,.034,'Panel D labels give actual retention under the total-variance threshold. eICU cohorts differ. Lower selected error refers to a subset.',color=gray,fontsize=9)
fig.savefig(H/'reliability.pdf');fig.savefig(H/'reliability.png',dpi=170);fig.savefig(H/'check.png',dpi=86)
