"""Aggregate consistency checks. No patient records required."""
from pathlib import Path
import csv, json, math
O=Path(__file__).resolve().parent/'results'
def read(name):
    with (O/(name+'.csv')).open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def by(r,k):return tuple(r[a] for a in k.split())
def equal(a,b):assert math.isclose(float(a),float(b),abs_tol=3e-7),(a,b)
assert json.loads((O/'cut.json').read_text())==dict(train_pairs=2793,low_gap=4.,high_gap=11.)
for seed in range(1203,1206):
    q=json.loads((O/f'fit_{seed}.json').read_text())
    assert set(q)=={a+b for a in 'SDF' for b in 'SDFC'}
    assert all(m['parameters']==15941 and 0<=m['epoch']<=40 and m['val']<=m['initial'] for m in q.values())
mae={by(r,'site group'):r for r in read('mae')}
for site,n,high,pats in [('mimic',8956,474,233),('eicu',6741,2060,373)]:
    assert sum(int(mae[site,g]['events']) for g in ('high','low','middle','unclassified'))==n
    assert int(mae[site,'high']['events'])==high and int(mae[site,'high']['patients'])==pats
for r in read('cross'):
    equal(mae[r['site'],r['group']][r['base']+r['history']],r['mae'])
for name,effects in [('comparisons','interaction'),('extended','extended_interaction')]:
    notes={}
    for r in read(name):
        equal(float(r['ref_mae'])-float(r['model_mae']),r['gain'])
        a=by(r,'site test reference model')
        if r['test']=='hold':
            for k,v in [('reference','ref_mae'),('model','model_mae')]:
                equal(mae[r['site'],r['group']][r[k]],r[v])
        notes[a,r['group']]=float(r['gain'])
    for r in read(effects):
        a=by(r,'site test reference model')
        equal(notes[a,'high']-notes[a,'low'],r['gain'])
for fn in O.glob('*.csv'):
    for r in read(fn.stem):
        for k in ('events','patients','clusters'):
            if k in r:assert int(r[k])>=10
        if r.get('lower'):assert float(r['lower'])<=float(r['upper'])
print('PASS: 36 matched fits, aggregate MAE, paired gains, interactions and cell sizes.')
