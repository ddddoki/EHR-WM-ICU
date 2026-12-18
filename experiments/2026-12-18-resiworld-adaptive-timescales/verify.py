"""Reconstruct reported summaries independently from the per-cell table."""
import csv,json,hashlib
from pathlib import Path
import numpy as np
root=Path(__file__).resolve().parent
def read(name):
    with (root/'results'/name).open(encoding='utf8') as f:return list(csv.DictReader(f))
for seed in (1203,1204,1205):
    m=json.loads((root/'results'/f'fit{seed}.json').read_text())
    for name in ['prepare.py','gates.py','PROTOCOL.md']:
        assert hashlib.sha256((root/name).read_bytes().replace(b'\r\n',b'\n')).hexdigest()==m['script_sha'][name]
    assert m['dense']['params']==m['sparse']['params']==8265
    for g in ['global_soft','global_sparse','dense','sparse']:
        assert m[g]['epoch']==np.argmin(m[g]['validation']) and len(m[g]['validation'])==25
raw=read('cells.csv');effects=read('effects.csv');it=read('interactions.csv')
keyed={(r['panel'],r['ref'],r['method'],r['group']):r for r in effects}
assert len(raw)==640 and len(keyed)==4*17*9 and len(it)==4*17*3
def close(x,y): np.testing.assert_allclose(float(x),y,atol=2e-12,rtol=0.)
for (panel,ref,method,group),r in keyed.items():
    def pick(k):
        rows=[x for x in raw if x['panel']==panel and x['method']==k]
        if 'feedback' in group:rows=[x for x in rows if x['feedback']=='4']
        if 'linear' in group:rows=[x for x in rows if x['feedback']=='0']
        if 'low' in group:rows=[x for x in rows if x['noise']=='0.2']
        if 'high' in group:rows=[x for x in rows if x['noise']=='0.6']
        return np.mean([[float(x['mae'+s]) for s in ('','1203','1204','1205')] for x in rows],axis=0)
    a,b=pick(ref),pick(method)
    close(r['mae_ref'],a[0]);close(r['mae_method'],b[0])
    close(r['gain_pct'],100*(a[0]-b[0])/a[0])
    for s,d in zip(('','1203','1204','1205'),a-b):close(r['gain'+s],d)
for r in it:
    coef={'feedback_minus_linear':{'feedback':1,'linear':-1},
          'low_minus_high':{'low':1,'high':-1},
          'feedback_x_low':{'feedback_low':1,'feedback_high':-1,'linear_low':-1,'linear_high':1}}[r['interaction']]
    rows=[(keyed[r['panel'],r['ref'],r['method'],k],v) for k,v in coef.items()]
    for key in ('gain','gain1203','gain1204','gain1205'):close(r[key],sum(float(a[key])*b for a,b in rows))
    close(r['hi95'],float(r['gain'])+sum((float(a['hi95'])-float(a['gain']))**2 for a,b in rows)**.5)
for r in read('weights.csv'):
    close(r['active'],sum(i*float(r['share'+str(i)]) for i in range(1,5)))
    assert abs(sum(float(r[j]) for j in ['direct','min10','min45','min90'])-1)<1.e-5
for r in read('diagnostics.csv'):
    close(r['mae_trained'],float(keyed[r['panel'],'E',r['trained'],r['group']]['mae_method']))
    close(r['gain'],float(r['mae_replacement'])-float(r['mae_trained']))
print('PASS: source hashes, selected epochs, 640 cell summaries, 612 paired comparisons, 204 interactions, weights and diagnostics')
