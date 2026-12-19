"""Patient-clustered comparisons, after averaging absolute errors over replicated draws."""
from pathlib import Path
import os,csv,numpy as np
H=Path(__file__).resolve().parent;P=H/'private';O=H/'results'
def save(name,rows):
 with (O/f'{name}.csv').open('w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
def main():
    regimes=['stable','independent','drift','ood','clean']
    keys=['single','dual','four','lin','lin45','k2','k13','bank','no_history_fit']
    rows=[];effects=[]
    n=1345
    w=np.random.default_rng(9821).multinomial(n,np.full(n,1/n),size=5000).astype(float)/n
    for block in ['archived',7041,7042,7043,'replicated']:
        per={}
        for reg in regimes:
            if block=='archived':
                a=np.load(P/f'sim_{reg}.npz')
                _,i,count=np.unique(a['pid'],return_inverse=True,return_counts=True)
                assert len(count)==n
                def score(k):return np.bincount(i,weights=np.abs(a[k]-a['truth']).mean(1))/count
                per[reg]={k:score(k) for k in keys+['rw','gru','ehr']}
            elif reg!='clean':
                seeds=[7041,7042,7043] if block=='replicated' else [block]
                aa=[np.load(P/f'rep_{s}_{reg}.npz') for s in seeds]
                per[reg]={k:np.mean([d[k] for d in aa],0) for k in keys}
        per['average']={k:np.mean([per[v][k] for v in regimes[:4]],0) for k in per['stable']}
        # Exploratory interaction. Keep the same patient in both regimes during each draw.
        per['persistent-reassigned']={k:per['stable'][k]-per['independent'][k] for k in per['stable']}
        for reg,v in per.items():
            for k,val in v.items():rows.append(dict(draw=block,regime=reg,model=k,mae=val.mean()))
            if block in ['archived','replicated']:
                tests=[(k,r) for k in ['four','single','dual'] for r in v if k!=r]
                mat=np.column_stack([v[ref]-v[k] for k,ref in tests])
                lo,hi=np.quantile(w@mat,[.025,.975],axis=0)
                for j,(k,ref) in enumerate(tests):
                    effects.append(dict(draw=block,regime=reg,model=k,ref=ref,gain=mat[:,j].mean(),lo=lo[j],hi=hi[j]))
    save('sim_mae',rows);save('sim_effect',effects)
if __name__=='__main__':main()
