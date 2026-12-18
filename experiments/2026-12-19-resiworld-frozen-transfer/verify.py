"""Verify aggregate tables without any restricted data or prior training run."""
import csv,json,math
from pathlib import Path
D=Path(__file__).resolve().parent/'results'
def one(rows,**f):
    rr=[r for r in rows if all(r[k]==v for k,v in f.items())]
    assert len(rr)==1,f
    return rr[0]
def same(x,y):assert abs(float(x)-float(y))<2e-6,(x,y)
allcsv={p.stem:list(csv.DictReader(p.open(encoding='utf8'))) for p in D.glob('*.csv')}
def data(k):return allcsv[k]
for key,rows in allcsv.items():
    assert rows
    for r in rows:
        assert None not in r and all(v!=None and v.lower() not in ('nan','inf','-inf') for v in r.values())
        if 'lo95' in r:assert float(r['lo95'])<=float(r['hi95'])
        if 'mae' in r and 'ref_mae' in r:
            same(float(r['ref_mae'])-float(r['mae']),r['gain'])
            same(float(r['gain'])/float(r['ref_mae'])*100,r.get('gain_pct',r.get('pct')))
        if 'pop_minus_model' in r:same(float(r['population_mae'])-float(r['mae']),r['pop_minus_model'])
for site in ['mimic','eicu']:
    a=json.loads((D/f'{site}_check.json').read_text())
    assert len(a['weights'])==12 and a['rows']==dict(mimic=8956,eicu=6741)[site]
    assert max(r['avg_mmHg'] for r in a['checks'])<.002
    assert max(r['max_mmHg'] for r in a['checks'])<.1
    if site=='mimic':saved=a['weights']
    else:assert a['weights']==saved
    z=data(site+'_clinical_metrics')
    tab=data(site+'_clinical_pairs')
    for r in tab:
        p=r['coverage']
        same(one(z,model=r['model'],selector=r['selector'],coverage=p)['mae'],r['mae'])
        same(one(z,model=r['ref'],selector=r['ref_selector'],coverage=p)['mae'],r['ref_mae'])
        if r['comparison']=='strongest_external':
            same(min(float(x['mae']) for x in z if x['coverage']==p and x['native']=='1'
                 and x['model'].startswith(('gru','ehr'))),r['ref_mae'])
        if r['comparison'].startswith('same_cases'):same(r['shared_weight'],1)
for name in ['within_gains','within_risk_gains']:
    rows=data('within_metrics' if name=='within_gains' else 'within_risk')
    for z in data(name):
        w=dict(panel=z['panel'])
        if 'selector' in z:w.update(coverage=z['coverage'],selector=z['selector'])
        left=one(rows,model=z['model'],**w)
        if 'selector' in z:w.update(selector=z['ref_selector'])
        right=one(rows,model=z.get('ref_model',z.get('ref')),**w)
        same(float(right['mae'])-float(left['mae']),z['gain'])
for r in data('contrast_summary'):
    w={k:r[k] for k in ['coverage','scope','scenario']}
    rr=[z for z in data('contrast_metrics') if all(z[k]==v for k,v in w.items())]
    same(one(rr,model=r['model'],selector=r['rule'])['mae'],r['mae'])
    same(one(rr,model=r['ref'],selector=r['ref_rule'])['mae'],r['ref_mae'])
    if r['comparison']=='strongest_external':
        same(min(float(z['mae']) for z in rr if z['model'].startswith(('gru','ehr'))
            and z['selector'] not in ['total','bdelta']),r['ref_mae'])
for r in data('population_check'):
    same(one(data('contrast_metrics'),model=r['model'],scenario=r['scenario'],scope='all')['mae'],r['mae'])
print('Validated',len(allcsv),'tables,',sum(map(len,allcsv.values())),'rows and both frozen checkpoint manifests.')
