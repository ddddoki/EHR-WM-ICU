"""Retrospective decomposition on identical cases. No fitted parameters are changed."""
import sys
from pathlib import Path
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent/'resiworld_real_persistence_20261223'))
from score import Sampler,load,B,J,L,SEEDS,ci,err,np,csv
def run(site):
    pid,cluster,y,g,_,p=load(site)
    z=np.load(B/('reserved.npz' if site=='mimic' else 'eicu.npz'))
    m=z['mask'];a=z['a'][m]
    if site=='mimic':
        np.testing.assert_allclose(np.load(L/'timecheck.npz')['a60'][-len(m):][m],a[:,:2],atol=1e-5)
    d=abs(a[:,2:]-a[:,1:2])
    ne=d[:,:,0].max(1)>1e-5
    co=d[:,:,1].max(1)>1e-5
    groups={'all':ne|~ne,'NE_only':ne&~co,'repeatable':g['main']==1,'repeatable_NE_only':(g['main']==1)&ne&~co}
    b=Sampler(pid,cluster)
    delta={k:p['record'+k]-p['holdR' if k=='R' else k] for k in 'SDFR'}
    sl=slice(0,8956) if site=='mimic' else slice(8956,None)
    old=np.mean([np.load(J/f'out_{seed}.npz')['record'][sl].astype(float) for seed in SEEDS],axis=0)
    delta['orig']=old-p['rw']
    for k,v in delta.items():
        assert v.shape==y.shape
        assert np.max(abs(v[~ne&~co]),initial=0)<.005
    for name,m in groups.items():
        counts=b.info(m)
        assert min(counts.values())>=10
        for anchor in ['H','C','rw']:
            losses={k:err(p[anchor]+v,y) for k,v in delta.items()}
            for ref,model in [('S','F'),('D','F'),('F','R'),('D','orig'),('F','orig')]:
                diff=np.abs(delta[ref]-delta[model])
                yield dict(site=site,group=name,anchor=anchor,ref=ref,model=model,**counts,
                    ref_mae=b.mean(m,losses[ref]),model_mae=b.mean(m,losses[model]),
                    increment_gap=b.mean(m,diff.mean(1)),
                    mean_abs_increment=b.mean(m,abs(delta[model]).mean(1)),
                    scored_gap=b.mean(m,err(diff,np.where(np.isfinite(y),0.,np.nan))),
                    event_max_gap_over_1=b.mean(m,(diff.max(1)>1.).astype(float)),
                    **ci(b.values(m,losses[ref]-losses[model])))
if __name__=='__main__':
    rows=[r for site in ('mimic','eicu') for r in run(site)]
    for r in rows:
        assert abs(r['gain'])<=r['scored_gap']+1e-6
        assert abs(r['ref_mae']-r['model_mae']-r['gain'])<1.e-6
        if r['anchor']=='H' and (r['ref']=='D' or r['group']=='all'):
            print(r['site'],r['group'],r['ref'],r['model'],*[round(float(r[k]),6) for k in ['increment_gap','mean_abs_increment','gain','lower','upper','event_max_gap_over_1']])
    with (here/'readout_check.csv').open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n')
        w.writeheader()
        for row in rows:w.writerow({k:round(float(v),9) if isinstance(v,(float,np.floating)) else v for k,v in row.items()})
