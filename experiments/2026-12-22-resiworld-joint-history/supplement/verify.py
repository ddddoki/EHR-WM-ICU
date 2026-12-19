# Validate the three supplementary aggregate checks without private inputs.
from pathlib import Path
import csv
from math import isclose
HERE=Path(__file__).resolve().parent
def rows(name):
    with (HERE/(name+'.csv')).open(encoding='utf-8-sig') as s:return list(csv.DictReader(s))
def mean(x):return sum(x)/len(x)
def eq(a,b):assert isclose(float(a),float(b),abs_tol=2e-6),(a,b)
F=rows('factorial')
assert len(F)==24
ref={(x['site'],x['task'],x['model']):x['mae'] for x in rows('../results/clinical_mae') if x['group']=='all'}
for r in F:
    a,b=r['site'],r['task']
    for k in ['rw','C','H']:
        eq(r[k],ref[a,b,k+'_orig_delta' if b=='record' and k!='rw' else k])
    d=r['comparison']
    if d=='interaction':v=float(r['D'])-float(r['J'])-float(r['C'])+float(r['H'])
    else:
        first,last=d.split('-')
        v=float(r[first])-float(r[last])
    eq(v,r['gain'])
P=rows('case_profiles_summary')
assert len(P)==18
assert sum(int(r['events']) for r in P if r['hour']=='pooled')==6434
for r in P:
    for k in ['base','routine','ehr_wm','gru']:
        eq(float(r[k+'_mae'])-float(r['final_mae']),r[k+'_minus_final_mae'])
    if r['hour']=='pooled':
        for k in ['observed_mean','base_mae','final_mae','gru_mae','routine_mae']:
            eq(r[k],mean([float(a[k]) for a in P if a['group']==r['group'] and a['hour']!='pooled']))
T=rows('timescale_examples')
assert len(T)==45
for s in ['10','45','90']:
    for a in [r for r in T if r['future_min']==s]:
        paired=[r for r in T if r['future_min']==s and r['horizon_h']==a['horizon_h']]
        assert len(paired)==3
        for b in paired:eq(a['truth'],b['truth'])
print('PASS: matched calibration features, complete-window strata, nine synthetic transitions.')
