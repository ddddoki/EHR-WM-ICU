"""Validate aggregate outputs only. Uses Python 3 standard library."""
import csv, math, json
from pathlib import Path
root=Path(__file__).resolve().parent
d=root/'results'
def load(n):
    with (d/(n+'.csv')).open(encoding='utf-8-sig') as fp:
        return list(csv.DictReader(fp))
def check(a,b,e=.00005):
    assert abs(float(a)-float(b))<e,(a,b,e)
def models(n,s='pooled'):
    return {r['model']:r for r in load(n) if r['panel']==s}
for name,excl in [('A',set()),('B',{'clean'})]:
    rows=load(name+'_ensemble')
    full=models(name+'_ensemble')
    for m,r in full.items():
        q=[v for v in rows if v['model']==m and v['panel'] not in (excl|{'pooled'})]
        assert len(q)==4
        check(r['mae'],sum(float(t['mae']) for t in q)/4,1e-6)
        check(r['mae'],float(r['magnitude'])+float(r['opposite']),1e-6)
    for r in rows:
        assert int(r['n'])==7842 and int(r['patients'])==1345
        assert all(math.isfinite(float(r[k])) for k in ['mae','sign','magnitude','opposite'])
a=models('A_ensemble')
check(a['rw']['mae'],1.17959)
check(a['anchor']['mae'],.76786)
check(a['anchor']['slope_save'],.14831)
check(a['to_online_weight']['mae'],a['rw']['mae'],1e-5)
q=models('C_ensemble')
check(q['cal_tau1']['cal_anchor_save'],.01864)
assert json.loads((d/'C_dev.json').read_text())['single']=='tau1'
for s,n,v in [('mimic',8956,7.62421),('eicu',6741,7.70735)]:
    c=models('C_'+s,s)
    assert int(c['rw']['n'])==n
    check(c['rw']['mae'],v)
    assert float(c['anchor']['rw_lo'])<0<float(c['anchor']['rw_hi'])
for r in load('B_interaction'):
    check(r['interaction'],float(r['stable'])-float(r['independent']),1e-8)
    if r['reference']=='no_history_fit':
        check(r['interaction'],.26504)
for r in load('B_recheck'):
    if r['baseline']=='no_history_fit' and r['setting']=='interaction':
        assert float(r['lo'])>.22
for r in load('B_select'):
    if r['rule']=='dose':
        check(r['mae_full'],models('B_ensemble',r['regime'])[r['predictor']]['mae'],1e-5)
print("OK: cohort sizes, original forecast, sign decomposition, controls, clinical guards, interaction and selection.")
