"""Check released, aggregate-only data against the prespecified cohorts."""
from pathlib import Path
import csv,math
f=Path(__file__).resolve().parent/'scores.csv'
rows=list(csv.DictReader(f.open(encoding="utf-8-sig")))
assert len(rows)==27
models={'ResiWorld','TFT','Chronos-2','Health-WM','EHR-WM','GRU','LOCF'}
expected={'mimic_new':(6679,1420,7101,1420),'mimic_late':(22789,1707,66671,1707),
          'eicu_common':(6712,690,33000,48),'eicu_late':(6877,709,33661,49)}
for key,cohort in expected.items():
    m={r['model']:r for r in rows if r['endpoint']==key}
    assert set(m)==(models-{'LOCF'} if key=='eicu_late' else models)
    ref=float(m['ResiWorld']['mae'])
    for model,r in m.items():
        assert tuple(int(r[k]) for k in ('events','patients','observed_slots','clusters'))==cohort
        assert int(r['draws'])==5000 and r['cluster']==('patient' if key.startswith('mimic') else 'hospital')
        x=float(r['mae'])
        assert float(r['lo95']) <= x <= float(r['hi95'])
        assert abs(float(r['gain_mmHg'])-(x-ref))<1.e-8
        assert float(r['gain_lo95']) <= float(r['gain_mmHg']) <= float(r['gain_hi95'])
    print(key,cohort,len(m),'models checked')
print('OK')
