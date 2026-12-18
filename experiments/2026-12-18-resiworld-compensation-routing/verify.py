"""Check aggregate estimates, direction and denominators without model checkpoints."""
from pathlib import Path
import csv,json,hashlib
import numpy as np
root=Path(__file__).resolve().parent
def table(name):
    with (root/'results'/(name+'.csv')).open() as f:return list(csv.DictReader(f))
def check(a,b,tol=1.e-10):
    np.testing.assert_allclose(a,b,rtol=0,atol=tol)
for sd in (1203,1204,1205):
    d=json.loads((root/'results'/f'train{sd}.json').read_text())
    for f in ['PROTOCOL.md','panels.py','route.py']:
        assert hashlib.sha256((root/f).read_bytes().replace(b'\r\n',b'\n')).hexdigest()==d['hash'][f]
    for k in ('gate','passive','active','replica'):
        c=d[k]['curve']
        assert len(c)==25 and d[k]['epoch']==np.argmin(c)
    assert d['replication_delta']<1.e-4
def val(r):
    return np.array([float(r[k]) for k in ['mae','seed1203','seed1204','seed1205']])
cells=table('cells')
index={(r['panel'],r['method'],int(r['index'])):r for r in cells}
assert len(index)==len(cells)==8*12*16
def matches(r,g):
    k=float(r['feedback'])>0;s=float(r['sd'])<.4
    return not (('linear' in g and k) or ('feedback' in g and not k) or ('low' in g and not s) or ('high' in g and s))
M={}
for r in table('mae'):
    p,g,k=r['panel'],r['group'],r['method']
    a=[index[p,k,i] for i in range(16) if matches(index[p,k,i],g)]
    assert int(r['n'])==sum(int(q['n']) for q in a)
    check(val(r),np.mean([val(q) for q in a],axis=0))
    M[p,g,k]=val(r)
assert len(M)==8*12*9
for (p,g,k),v in M.items():
    if p=='none' and k not in ('direct45','GRU'):check(v,M[p,g,'E'])
for r in table('effects'):
    p,g,k,j=r['panel'],r['group'],r['method'],r['ref']
    a,b=M[p,g,j],M[p,g,k]
    check([float(r[z]) for z in ('base','candidate','gain_pct','gain','gain1203','gain1204','gain1205')],[a[0],b[0],100*(a[0]-b[0])/a[0],*(a-b)])
    check((float(r['hi95'])+float(r['lo95']))/2,a[0]-b[0])
for r in table('retention'):
    p,g=r['panel'],r['group']
    a,b,c=(M[p,g,k] for k in ('E','single_l1','aware'))
    check([float(r[z]) for z in ('margin80','margin1203','margin1204','margin1205')],.2*a+.8*b-c)
    if r['retained_pct']:check(float(r['retained_pct']),100*(a[0]-c[0])/(a[0]-b[0]),1e-7)
for r in table('routing'):
    for keys in [('active_component','passive_component','replay_component'),('direct','min10','min45','min90')]:
        check(sum(float(r[z]) for z in keys),1,1e-5)
for r in table('diagnostic'):
    assert all(0<=float(r[k])<=1 for k in ('auc','score_feedback','score_passive','tpr','fpr'))
print('PASS: code hashes, selected epochs, reproduction,',len(index),'cells,',len(M),'means,',len(table('effects')),'paired contrasts, retention, fallback, gate weights.')
for sd in (1203,1204,1205):
    d=json.loads((root/'results'/f'shape{sd}.json').read_text())
    assert d['sha']==hashlib.sha256((root/'shape.py').read_bytes().replace(b'\r\n',b'\n')).hexdigest()
    a=json.loads((root/'results'/f'ablate{sd}.json').read_text())
    for f,expected in a['hash'].items():
        assert expected==hashlib.sha256((root/f).read_bytes().replace(b'\r\n',b'\n')).hexdigest()
    for record in [a]+[v for v in d.values() if isinstance(v,dict)]:
        assert len(record['curve'])==25 and record['epoch']==np.argmin(record['curve'])
    assert a['parameters']==d['factual']['parameters']
data=table('final_cells')
ci={(r['panel'],r['method'],int(r['index'])):r for r in data}
assert len(ci)==len(data)==10*16*14
F={}
for r in table('final_mae'):
    p,g,m=r['panel'],r['group'],r['method']
    a=[ci[p,m,i] for i in range(16) if matches(ci[p,m,i],g)]
    assert int(r['n'])==sum(int(q['n']) for q in a)
    check(val(r),np.mean([val(q) for q in a],axis=0))
    F[p,g,m]=val(r)
assert len(F)==10*9*14
for key,v in F.items():
    p,g,k=key
    if key in M:check(M[key],v)
    if p=='none' and k not in ('direct45','GRU'):check(v,F[p,g,'E'])
for r in table('final_effects'):
    p,g,k,j=r['panel'],r['group'],r['method'],r['ref']
    a,b=F[p,g,j],F[p,g,k]
    check([float(r[z]) for z in ('base','candidate','gain_pct','gain','gain1203','gain1204','gain1205')],[a[0],b[0],100*(a[0]-b[0])/a[0],*(a-b)])
    check((float(r['lo95'])+float(r['hi95']))/2,a[0]-b[0])
for r in table('final_retention'):
    p,g=r['panel'],r['group']
    a,b,c=(F[p,g,k] for k in ('E','single_l1','factual'))
    check([float(r[z]) for z in ('margin80','margin1203','margin1204','margin1205')],.2*a+.8*b-c)
    if r['retained_pct']:check(float(r['retained_pct']),100*(a[0]-c[0])/(a[0]-b[0]),1e-7)
for r in table('final_weights'):
    check(sum(float(r[z]) for z in ('direct','min10','min45','min90')),1,1e-5)
print('PASS: follow-up on',len(ci),'cells,',len(F),'means,',len(table('final_effects')),'paired contrasts, ablation size and common rows.')
