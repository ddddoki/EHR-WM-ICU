"""Check aggregate tables without patient data, model checkpoints or PyTorch."""
from pathlib import Path
import io,csv,json,math
H=Path(__file__).resolve().parent/'results'
def rows(n):return list(csv.DictReader(io.StringIO((H/(n+'.csv')).read_text(encoding='utf8'))))
def eq(a,b,atol=1.e-6):assert abs(float(a)-float(b))<atol,(a,b)
def lookup(data,keys):
    d={tuple(x[k] for k in keys):float(x['mae']) for x in data}
    assert len(d)==len(data)
    return d
for mask,keys in [('clinical',['site','task','group']),('sim',['draw','regime'])]:
    vals=lookup(rows(mask+'_mae'),keys+['model'])
    for row in rows(mask+('_effect' if mask=='sim' else '_gain')):
        prefix=tuple(row[k] for k in keys)
        eq(vals[prefix+(row['ref'],)]-vals[prefix+(row['model'],)],row['gain'])
        assert float(row['lo'])<=float(row['hi'])
    if mask=='clinical':c=vals
    else:s=vals
for site,n,old in [('reserved',8956,7.62995),('eicu',6741,7.70882)]:
    eq(c[site,'hold','all','rw'],old,.0001)
    rr=[x for x in rows('clinical_mae') if x['site']==site and x['group']=='all']
    assert all(int(x['events'])==n for x in rr)
    a=lookup(rows('clinical_seeds'),['site','seed','model'])
    for seed in ('1203','1204','1205'):
        config=json.loads((H/f'fit_{seed}.json').read_text())
        for k in 'CDHJ':assert config[k]['parameters']==15941 and 0<=config[k]['epoch']<=40
        assert a[site,seed,'H']<a[site,seed,'rw']
for (draw,reg,k),v in s.items():
    if reg=='average':eq(v,sum(s[draw,r,k] for r in ('stable','drift','independent','ood'))/4)
    if reg=='persistent-reassigned':eq(v,s[draw,'stable',k]-s[draw,'independent',k])
    if draw=='replicated':eq(v,sum(s[d,reg,k] for d in ('7041','7042','7043'))/3)
for x in rows('history_sim'):
    assert float(x['step_check'])<.001
    for k in ('four','single','bank','rw','gru','ehr','k2'):eq(s['archived',x['regime'],k],x[k])
print('Verified clinical denominators, three matched seeds, simulated draws, paired gains and interactions.')
