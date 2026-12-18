"""Independent consistency checks on all published aggregate tables."""
from pathlib import Path
import hashlib,json,csv
import numpy as np
ROOT=Path(__file__).resolve().parent
def read(name):
    with (ROOT/'results'/name).open(encoding='utf8') as f:return list(csv.DictReader(f))
def sha(name):return hashlib.sha256((ROOT/name).read_bytes().replace(b'\r\n',b'\n')).hexdigest()
for seed in [1203,1204,1205]:
    d=json.loads((ROOT/'results'/f'fit{seed}.json').read_text())
    for k in ('learn.py','fresh.py','PROTOCOL.md'): assert sha(k)==d['sha'][k]
    for k in ('projected','factual','soft','temperature','global','unguarded','factual_cs'):
        info=d[k]
        assert len(info['curve'])==25 and info['epoch']==np.argmin(np.array(info['curve'])[:,int(info['select']=='centered')])
    d=json.loads((ROOT/'results'/f'paired{seed}.json').read_text())
    assert sha('extra.py')==d['script']
    for k in ('pair_l1','pair_l2','pair_soft'):assert d[k]['epoch']==np.argmin(d[k]['curve'])
cells=read('cells.csv')
design={int(r['index']):(int(r['feedback'])>0,float(r['sd'])<.4) for r in cells}
assert len(design)==16
def group(g,j):
    f,l=design[j]
    if ('feedback' in g and not f) or ('linear' in g and f):return False
    if ('low' in g and not l) or ('high' in g and l):return False
    return True
def verify(data,results):
    index={(r['panel'],r['method'],int(r['index'])):np.array([float(r[k]) for k in ('mae','mae1203','mae1204','mae1205')]) for r in data}
    assert len(index)==len(data)
    for r in results:
        def value(k):return np.mean([index[r['panel'],k,j] for j in range(16) if group(r['group'],j)],axis=0)
        a,b=value(r['ref']),value(r['method'])
        y=np.array([float(r[k]) for k in ['mae_ref','mae_method','gain_pct','gain','gain1203','gain1204','gain1205']])
        np.testing.assert_allclose(y,[a[0],b[0],100*(a[0]-b[0])/a[0],*(a-b)],atol=1.e-10,rtol=0)
        assert abs(2*float(r['gain'])-float(r['lo95'])-float(r['hi95']))<1.e-12
    print('verified',len(index),'cells and',len(results),'paired comparisons')
    return index
effects=read('effects.csv')
a=verify(cells,effects)
b=verify(read('extra_cells.csv'),read('extra_effects.csv'))
for k in a.keys()&b.keys():np.testing.assert_allclose(a[k],b[k],atol=1.e-9,rtol=0)
assert len(a.keys()&b.keys())>=16*5*6
for k in ['projected','factual','soft','temperature','global','pair_l1','pair_l2','pair_soft']:
    idx=b if k.startswith('pair_') else a
    for j in range(16):np.testing.assert_array_equal(idx['none',k,j],idx['none','E',j])
for r in read('weights.csv')+read('extra_weights.csv'):
    assert abs(sum(float(r[k]) for k in ('direct','min10','min45','min90'))-1)<1.e-5
ref={(r['panel'],r['ref'],r['method'],r['group']):r for r in effects}
for r in read('interactions.csv'):
    c={'feedback_minus_linear':[('feedback',1),('linear',-1)],'low_minus_high':[('low',1),('high',-1)],
       'feedback_x_low':[('feedback_low',1),('feedback_high',-1),('linear_low',-1),('linear_high',1)]}[r['contrast']]
    v=[(ref[r['panel'],r['ref'],r['method'],g],s) for g,s in c]
    for key in ('gain','gain1203','gain1204','gain1205'):assert abs(sum(float(q[key])*s for q,s in v)-float(r[key]))<1.e-12
    assert abs(sum((float(q['hi95'])-float(q['gain']))**2 for q,s in v)**.5-(float(r['hi95'])-float(r['gain'])))<1.e-12
print('PASS: source hashes, selected epochs, common cells, exact fallback, all gain directions and interactions')
for d in json.loads((ROOT/'results/control_epochs.json').read_text()).values():
    for m in d.values():assert m['epoch']==np.argmin(m['curve']) and len(m['curve'])==25
controls=read('controls.csv')
matching=read('matching.csv')
assert len(controls)==6*9*7 and len(matching)==6*9*2*2
means={}
for r in read('extra_effects.csv')+controls+matching:
    p,g=r['panel'],r['group']
    m=float(r['mae_method'])
    key='mae_ref' if 'ref' in r else 'mae_shuffled'
    u=float(r[key])
    assert abs(u-m-float(r['gain']))<1.e-11 and abs(100*(u-m)/u-float(r['gain_pct']))<1.e-9
    assert abs(float(r['lo95'])+float(r['hi95'])-2*(u-m))<1.e-11
    ref=r['ref'] if 'ref' in r else ('shuffled' if r['method']=='pair_l1' and r['shuffle']=='full' else r['shuffle']+'_'+r['method'])
    for model,value in [(ref,u),(r['method'],m)]:
        assert abs(means.setdefault((p,g,model),value)-value)<1.e-10
for (p,g,m),v in means.items():
    if p=='none' and m in ('pair_l1','pair_l2','pair_soft','single_l1','pair_global','level_l1','projected','soft','shuffled'):
        assert abs(v-means[p,g,'E'])<1.e-12
    if g=='all':
        for x,y in [('linear','feedback'),('high','low')]:
            assert abs(2*v-means[p,x,m]-means[p,y,m])<1.e-10
print('PASS: control epochs, control and permutation tables, cross-table agreement, subgroup means')
