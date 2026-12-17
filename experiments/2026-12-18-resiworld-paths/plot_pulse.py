"""Plot the exploratory paired perturbation sweep, in simulated signal units."""
import csv
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FormatStrFormatter
H=Path(__file__).resolve().parent
with (H/'sim'/'pulse.csv').open() as f:
    records=list(csv.DictReader(f))
x=np.array([0,25,50,100])
def series(m,k='mae'):
    d={round(float(a['drop'])*100):float(a[k]) for a in records if a['model']==m}
    return np.array([d[i] for i in x])
blue='#0F4D92';ink='#192F44';green='#107C73';grey='#62768B'
plt.rcParams.update({'font.family':'sans-serif','font.sans-serif':['Arial','Helvetica','DejaVu Sans'],'font.size':13,'text.color':ink,'axes.labelcolor':ink,'xtick.color':grey,'ytick.color':grey,'axes.spines.right':False,'axes.spines.top':False,'axes.linewidth':1.3,'axes.edgecolor':'#9AA9B5','pdf.fonttype':42})
fig,(a,b)=plt.subplots(1,2,figsize=(12.3,4.9))
fig.subplots_adjust(top=.76,left=.082,bottom=.23,right=.963,wspace=.28)
fig.text(.036,.92,'Does historical dose variation make replay more useful?',weight='bold',fontsize=19)
fig.text(.036,.842,'Frozen models   /   4,096 additional simulated histories   /   Past reduction sustained for 60 minutes, then reversed',color=grey)
delta=series('joint_prior','delta')
a.errorbar(x,delta,yerr=[delta-series('joint_prior','lo'),series('joint_prior','hi')-delta],lw=2.4,color=blue,marker='o',ms=7,capsize=5)
a.set_ylabel('MAE reduction from replay')
a.set_ylim(-.0005,.0121);a.yaxis.set_major_formatter(FormatStrFormatter('%.3f'))
b.plot(x,series('joint'),marker='s',ls='--',color=grey,lw=2.2,label='Random')
b.plot(x,series('bd_50pct'),marker='o',color=green,lw=2.4,label='Low disagreement')
b.legend(frameon=False,loc='lower left',fontsize=11.5)
b.set_ylabel('MAE at 50% coverage')
for panel in (a,b):
    panel.set_xticks(x,labels=[f'{i}%' for i in x])
    panel.set_xlabel('Earlier dose reduction')
    panel.set_axisbelow(True);panel.grid(axis='y',lw=.7,color='#DFE7EC')
fig.text(.035,.045,'Left shows the paired difference between prior-only and updated weights with 95% intervals. Right compares selection rules on the same forecasts.',fontsize=10.7,color=grey)
for ext in ('png','pdf'):fig.savefig(H/('pulse.'+ext),dpi=300)
fig.savefig(H/'pulse_preview.png',dpi=105)
