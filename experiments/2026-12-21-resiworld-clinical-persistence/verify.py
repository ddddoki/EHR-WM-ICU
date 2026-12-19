"""Validate the aggregate release. No patient arrays or model files are needed."""
import json,csv,math
from pathlib import Path
H=Path(__file__).resolve().parent
def rows(name):
 with (H/'results'/(name+'.csv')).open() as f:return list(csv.DictReader(f))
for seed in range(1203,1206):
 q=json.loads((H/'results'/f'train{seed}.json').read_text())
 assert len(q)==len({x['label'] for x in q})==34
 assert all(x['params']==5869 and x['seed']==seed and math.isfinite(x['val']) for x in q)
for site,n in [('reserved',7842),('eicu',6085)]:
 b=next(a for a in rows('bundle') if a['site']==site and a['group']=='all')
 assert int(b['n'])==n
 for q in rows('plan_support'):
    if q['site']!=site:continue
    nums=[int(q['m'+str(i)]) for i in range(90,241,30) if q['m'+str(i)]!='<10']
    assert nums==sorted(nums,reverse=True)
for name in ['effects','sim_effect','bundle_forecast']:
 for x in rows(name):
    assert float(x['lo'])<float(x['hi']) and math.isfinite(float(x['gain']))
a={(r['site'],r['task'],r['group'],r['model']):float(r['mae']) for r in rows('mae')}
for r in rows('effects'):
 prefix=r['site'],r['task'],r['group']
 assert abs(a[prefix+(r['ref'],)]-a[prefix+(r['model'],)]-float(r['gain']))<1e-6
for site,val in [('reserved',7.630),('eicu',7.709)]:
 assert abs(a[site,'hold','all','rw']-val)<.001
b={(r['regime'],r['model']):float(r['mae']) for r in rows('simulation')}
for k,v in [('stable',.664),('independent',.925),('drift',.764),('ood',.663),('clean',.391)]:
 assert abs(b[k,'bank']-v)<.0015
for r in rows('sim_effect'):
 if (r['regime'],r['model']) in b:
    assert abs(b[r['regime'],r['ref']]-b[r['regime'],r['model']]-float(r['gain']))<1e-6
for name in ['control_sim','control_clinical']:
 for x in rows(name):
    assert abs(float(x['base'])-float(x['mae'])-float(x['gain']))<1.e-6
    assert float(x['lo'])<=float(x['hi'])
    if 'site' in x and x['ref']=='rw':
        assert abs(float(x['base'])-a[x['site'],'hold','all','rw'])<1.e-6
for site,n in [('reserved',8956),('eicu',6741)]:
 for x in rows('case_selection'):
    if x['site']!=site:continue
    frac=float(x['coverage'])
    avg=frac*float(x['mae'])+(1-frac)*float(x['rejected'])
    assert abs(avg-a[site,'hold','all',x['model']])<1.e-6
    assert math.isfinite(avg)
 combined=[x for x in rows('mae') if x['site']==site and x['group']=='all']
 assert all(int(x['n'])==n for x in combined)
print('Validated 102 head/update fits, archived controls, cohort counts and paired differences.')
