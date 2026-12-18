"""Offline checks against published summaries. Does not require clinical files."""
import csv,hashlib,json
from pathlib import Path
D=Path(__file__).resolve().parent
O=D/'results'
def sha(name):return hashlib.sha256((D/name).read_bytes().replace(b'\r\n',b'\n')).hexdigest()
def same(x,y):assert abs(float(x)-float(y))<1.e-7,(x,y)
def data(name):return json.loads((O/(name+'.json')).read_text())
S={p.stem:list(csv.DictReader(p.open())) for p in O.glob('*.csv')}
assert set(S)=={'bridge','sim_metrics','sim_pairs'}|{a+'_'+b for a in ['mimic','eicu'] for b in ['metrics','pairs','movement']}
for path in D.glob('*.py'):compile(path.read_text(encoding='utf8'),str(path),'exec')
for v in S.values():
    for r in v:
        assert not any(k in r for k in ['subject_id','patient_id','stay_id','pid','hospital_id'])
        assert not any(x.lower() in ['nan','inf','-inf'] for x in r.values())
        if 'lo95' in r:assert float(r['lo95'])-1.e-8<=float(r.get('estimate',r.get('auc')))<=float(r['hi95'])+1.e-8
for i in [1203,1204,1205]:
    train=data('clinical'+str(i))
    assert train['train']==17469 and train['selection']==313
    for k in ['PROTOCOL.md','online.py']:assert train['sha'][k]==sha(k)
    for k in ('gru_adapt','ehr_adapt','rw_online','rw_level','rw_adapt'):
        m=train[k];assert len(m['curve'])==21 and m['curve'][m['epoch']]==min(m['curve'])
for site,n,p,h in [('mimic',8956,1445,1445),('eicu',6741,698,49)]:
    rr=S[site+'_metrics']
    look={(r['group'],r['model']):r for r in rr}
    assert len(look)==len(rr)
    f=look['primary','rw_online']
    assert (int(f['events']),int(f['patients']),int(f['clusters']))==(n,p,h)
    assert data(site+'_time')['visible_aligned']==n
    for r in S[site+'_pairs']:
        for key in ['estimate','seed1203','seed1204','seed1205']:
            same(r[key],float(look[r['group'],r['ref']][key])-float(look[r['group'],r['model']][key]))
assert data('sim_fit')['hash']['sim.py']==sha('sim.py')
assert len(S['sim_metrics'])==324 and len(S['sim_pairs'])==540
def sk(r,k=''):return (r['panel'],r['noise'],r['metric'],r[k+'minutes'],r['ref' if k else 'model'])
q={sk(r):r for r in S['sim_metrics']}
assert len(q)==324
for r in q.values():
    if r['metric']=='order_auc_passive':same(r['estimate'],.5)
for r in S['sim_pairs']:
    for key in ['estimate','seed1203','seed1204','seed1205']:
        same(r[key],(1 if 'auc' in r['metric'] else -1)*(float(q[sk(r)][key])-float(q[sk(r,'ref_')][key])))
assert len(S['bridge'])==24
for r in S['bridge']:
    if r['signal']=='initial':same(r['auc'],.5)
    assert int(r['patients'])==1445 and int(r['pairs'])==8956
assert (D/'online.pdf').read_bytes().startswith(b'%PDF') and (D/'online.png').read_bytes().startswith(b'\x89PNG')
print('Verified',sum(map(len,S.values())),'rows, 3 seeds, both clinical panels, both simulation grids and the checkpoint test.')
