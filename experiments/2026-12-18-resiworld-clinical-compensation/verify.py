"""Audit the aggregate export. No individual forecasts or source data required."""
from pathlib import Path
import json,numpy as np,csv,hashlib
H=Path(__file__).resolve().parent
def read(name):
    with (H/'results'/f'{name}.csv').open(encoding='utf8') as f:return list(csv.DictReader(f))
def info(name):
    return json.loads((H/'results'/f'{name}.json').read_text())
def sha(name):
    return hashlib.sha256((H/name).read_bytes().replace(b'\r\n',b'\n')).hexdigest()
for s in (1203,1204,1205):
    obj=info(f'fit{s}')
    assert obj['n_train']==42898 and obj['n_validation']==767 and obj['aux_train']==38392
    for key in ('PROTOCOL.md','clinical_gate.py'):assert sha(key)==obj['sha'][key]
    assert obj['score_params']==937 and obj['arm']['joint']['parameters']==obj['arm']['no_score']['parameters']==2212
    assert obj['external_max_diff']<5e-5
    for a in obj['arm'].values():
        assert len(a['mae_curve'])==25 and a['epoch']==np.argmin(a['mae_curve'])
assert info('internal_check')['registry_overlap']==0
assert info('external_check')['archive_mae_verified'] and info('external_check')['hospitals']==49
for prefix,n,p in [('internal',89,80),('external',87,77)]:
    inner=prefix=='internal'
    value='mae' if inner else 'estimate'
    lo,hi=('lo95','hi95') if inner else ('site_lo','site_hi')
    rows=read(prefix+'_metrics');eff=read(prefix+'_pairs')
    def key(r):return r['group'],r.get('window','late')
    d={(*key(r),r['model']):r for r in rows}
    assert len(rows)==len(d)==n and len(eff)==p
    for r in eff:
        a=d[(*key(r),r['ref'])];b=d[(*key(r),'joint')]
        assert a['patients']==b['patients']==r['patients'] and a['observed_slots']==b['observed_slots']==r['observed_slots']
        assert float(r[lo])<=float(r[hi])
        assert abs(float(a[value])-float(b[value])-float(r['estimate']))<1e-9
        for j in ['seed1203','seed1204','seed1205']:
            if a[j]:assert abs(float(a[j])-float(b[j])-float(r[j]))<1e-9
        if inner:assert abs(float(r['estimate']))<=float(r['mean_abs_shift'])+1e-8
    joint=d['all','late','joint']
    assert int(joint['patients'])==(1707 if inner else 709)
    assert int(joint['observed_slots'])==(66671 if inner else 33661)
    if inner:
        assert int(d['early','late','joint']['origins'])==6679
        for r in read('diagnosis'):
            assert abs(float(r['mean_joint_mae'])-float(joint[value]))<1.e-8
            assert abs(float(r['mae'])-float(r['gain'])-float(joint[value]))<1.e-8
    else:
        assert int(d['fresh_all10','late','joint']['hospitals'])==10
        assert int(d['fresh_all10','late','joint']['patients'])==39
    print(prefix,len(rows),'estimates;',len(eff),'paired differences verified')
print('PASS: source, training, selection, archived alignment, estimates, seed directions and diagnostics')
