"""Sanity checks for the published aggregate files. Standard library only."""
from pathlib import Path
from statistics import mean
from math import isclose, isfinite
import csv
import json

root = Path(__file__).resolve().parent / 'results'


def get(stem):
    with (root/(stem+'.csv')).open(encoding='utf-8-sig',newline='') as f:
        rows = list(csv.DictReader(f))
    assert rows and all(None not in row for row in rows)
    for row in rows:
        for name in ('patients', 'events', 'clusters'):
            if name in row:
                assert int(row[name]) >= 10
        if 'lower' in row:
            assert float(row['lower']) <= float(row['upper'])
        for v in row.values():
            if v:
                assert v.lower() not in {'nan','inf','-inf'}
    return rows


def close(v,u):
    assert isfinite(float(v)) and isclose(float(v),float(u),abs_tol=2e-7), (v,u)


runs = get('training')
assert len(runs)==42 and {int(r['parameter_count']) for r in runs}=={11189}
spec=json.loads((root/'selection.json').read_text(encoding='utf8'))
for arm,v in spec['mean_dev'].items():
    trials=[r for r in runs if r['arm']==arm]
    assert sorted(int(r['seed']) for r in trials)==[1203,1204,1205]
    close(mean(float(r['val']) for r in trials),v)
    if arm in ('D','E','F'):
        assert min(float(r['node_gradient']) for r in trials)>0
for name,chosen in spec['chosen'].items():
    candidates={k:v for k,v in spec['mean_dev'].items() if k.startswith(name)}
    assert min(candidates,key=candidates.get)==chosen
device=json.loads((root/'device_check.json').read_text(encoding='utf8'))
alt=spec['mean_dev'].copy()
alt['B13']+=(device['new']['val']-device['old']['val'])/3
close(alt['B13'],device['dev'])
assert min((key for key in alt if key.startswith('B')), key=alt.get)==device['alternative_choice']

def key(r):
    return r['site'],r['task'],r['group']


mae={(key(r),r['model']):float(r['mae']) for r in get('clinical_mae')}
allrows=[r for r in get('clinical_mae') if r['task']=='hold' and r['group']=='all']
for site,counts in [('mimic',(8956,1445,1445)),('eicu',(6741,698,49))]:
    rr=[r for r in allrows if r['site']==site]
    assert {r['model'] for r in rr} >= set('ABCDEF')|{'SC','H','GRU','EHR'}
    assert all(tuple(int(r[k]) for k in ('events','patients','clusters'))==counts for r in rr)
    print(site, ' '.join(r['model']+'='+format(float(r['mae']),'.5f') for r in rr))
for file in ('clinical_pairs','matched_controls','hospital_check'):
    for r in get(file):
        close(r['gain'], float(r['ref_mae'])-float(r['model_mae']))
        if file=='clinical_pairs':
            for m,f in [('reference','ref_mae'),('model','model_mae')]:
                close(r[f],mae[key(r),r[m]])
for r in get('clinical_sites'):
    close(r['patient_gain'],mae[key(r),r['reference']]-mae[key(r),r['model']])
for r in get('personal'):
    close(r['gain'],float(r['mean_nodes_mae'])-float(r['personal_mae']))
    close(r['personal_mae'],mae[(r['site'],'hold','all'),r['model']])
sd={(r['site'],r['group'],r['plan'],r['model']):float(r['weighted_sd']) for r in get('path_spread')}
for r in get('path_comparisons'):
    k=r['site'],r['group'],r['plan']
    close(r['sd_increase'],sd[k+(r['model'],)]-sd[k+(r['reference'],)])
for r in get('timescales'):
    x=[float(r['r'+str(i)]) for i in range(1,5)]
    assert x==sorted(x) and min(x)>=0 and max(x)<=90
sim={(r['regime'],r['model']):float(r['mean']) for r in get('simulation_mae')}
for reg,m in sim:
    if reg=='mean':
        close(sim[reg,m],mean(sim[g,m] for g in ['stable','independent','drift','ood']))
        close(sim['stable_minus_independent',m],sim['stable',m]-sim['independent',m])
for r in get('simulation_pairs'):
    close(r['gain'],sim[r['regime'],r['reference']]-sim[r['regime'],r['model']])
print('Aggregate consistency checks passed.')
