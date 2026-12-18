"""Aggregate-only integrity and algebra checks. No clinical archives needed."""
import csv,hashlib,json,math
from pathlib import Path
D=Path(__file__).resolve().parent
O=D/'results'
def close(a,b):assert abs(float(a)-float(b))<1.e-6,(a,b)
def one(table,**kw):
    a=[r for r in rows[table] if all(r[k]==v for k,v in kw.items())]
    assert len(a)==1
    return a[0]
rows={p.stem:list(csv.DictReader(p.open(encoding='utf8'))) for p in O.glob('*.csv')}
assert set(rows)=={'sim','history_ceiling','history','reliability','ridge'}|{a+'_'+b for a in ['mimic','eicu'] for b in ['contrasts','ranges','thin','update']}
for f in D.glob('*.py'):compile(f.read_text(encoding='utf8'),str(f),'exec')
for name,r in rows.items():
    assert r and not set(r[0]).intersection(['pid','subject_id','stay_id','id','site','charttime'])
    for v in r:
        assert not any(z.lower() in ('nan','inf','-inf') for z in v.values())
        if 'lo95' in v:
            mid='auc' if name=='sim' else 'estimate'
            assert float(v['lo95'])-1e-9<=float(v[mid])<=float(v['hi95'])+1e-9
assert len(rows['sim'])==18 and len(rows['history_ceiling'])==42
for v in rows['history_ceiling']:
    assert .5<=float(v['accuracy'])<=float(v['dense_accuracy'])+1.e-9
    assert max(float(v[x]) for x in ['bank_max_error','solver_max_error'])<1.e-5
for s in [1203,1204,1205]:
    z=json.loads((O/f'fit{s}.json').read_text())
    assert z['seed']==s and z['train_valid']==38392
    for name in ['PROTOCOL.md','probe.py']:
        assert hashlib.sha256((D/name).read_bytes().replace(b'\r\n',b'\n')).hexdigest()==z['sha'][name]
for site,full,joint,num,patients in [('mimic',8.055464,8.055076,22789,1707),('eicu',8.852995,8.851474,6877,709)]:
    def r(k):return float(one(site+'_ranges',group='all',variable=k)['estimate'])
    b=one(site+'_contrasts',group='all',method='joint',ref='full')
    assert int(b['events'])==num and int(b['patients'])==patients
    close(r('full_mae'),full);close(b['mae'],joint)
    assert r('joint_move')<=r('tv_bound')<=r('bound')<=.5*r('individual_spread')
    for row in rows[site+'_contrasts']:
        if row['ref']=='full':
            v=one(site+'_ranges',group=row['group'],variable='full_mae')
            close(float(row['mae'])+float(row['estimate']),v['estimate'])
    for group in ['any','two']:
        upd=lambda m,ref:float(one(site+'_update',group=group,model=m,ref=ref)['estimate'])
        close(upd('level_then_path','full'),upd('level','full')+upd('level_then_path','level'))
        if group=='two':close(upd('level_then_path','level'),one(site+'_thin',contrast='two')['estimate'])
    def thin(k):return float(one(site+'_thin',contrast=k)['estimate'])
    for t in ('30min','60min','two'):
        close(thin(t),thin(t+'_simple_mae')-thin(t+'_routing_mae'))
    for t in ('30','60'):
        close(thin('two_minus_'+t),thin('routing_gain_vs_'+t+'min')-thin('simple_gain_vs_'+t+'min'))
u=json.loads((O/'update.json').read_text())
assert u['events']==37178 and u['patients']==3076
for k in ('level','path'):
    v=u[k+'_errors'];close(u[k],v.index(min(v))/20.)
assert (D/'signal.pdf').read_bytes().startswith(b'%PDF') and (D/'signal.png').read_bytes().startswith(b'\x89PNG')
print('Verified',len(rows),'aggregate tables,',sum(map(len,rows.values())),'rows, 3 seeds and both clinical panels.')
