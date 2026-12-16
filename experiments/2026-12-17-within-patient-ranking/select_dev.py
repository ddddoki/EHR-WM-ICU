from pathlib import Path
from rank import *
from sklearn.metrics import roc_auc_score
import json,os,sys
os.umask(0o077)
H=Path(sys.argv[1]);root=Path(__file__).resolve().parent
a=dict(np.load(H/'tensors.npz'));w=a['weight'];y=a['y']
i=a['pos'].astype(int);j=a['neg'].astype(int);pw=a['pairwt']
z=[np.load(H/f'out{k}.npz') for k in [1203,1204,1205]]
pr=np.mean([d['oof'].astype(float) for d in z],0)
def score(p):
    return dict(auc=roc_auc_score(y,p,sample_weight=w),brier=float(np.average((y-p)**2,weights=w)),paired=float(np.average((p[i]>p[j])+.5*(p[i]==p[j]),weights=pw)))
grid=[[score(p) for p in g] for g in pr]
e=min(range(len(EPOCHS)),key=lambda k:grid[0][k]['brier'])
base=grid[0][e]
ok=[k for k in range(1,len(LAM)) if grid[k][e]['auc']>=base['auc']-.002 and grid[k][e]['brier']<=base['brier']+.002]
choice=max(ok,key=lambda k:grid[k][e]['paired']) if ok else 1
sel=dict(epoch=EPOCHS[e],lam=LAM[choice],valid_weights=[LAM[k] for k in ok],epochs=EPOCHS,weights=LAM,grid=grid)
(root/'selection.json').write_text(json.dumps(sel,indent=1))
print('epoch',EPOCHS[e], 'weight',LAM[choice],ok)
for k in range(4):print(LAM[k],grid[k][e])
np.savez(H/'coeff.npz',scores=np.stack([d['reserved'][:,e] for d in z]),logistic=z[0]['logtest'],selected=choice,epoch=EPOCHS[e])
