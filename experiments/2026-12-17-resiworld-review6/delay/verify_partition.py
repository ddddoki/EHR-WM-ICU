"""Audit registry separation locally. This utility exports counts only."""
import csv, gzip, json, hashlib
from pathlib import Path
H=Path(__file__).resolve().parent
base=H.parent.parent
d={'development':set(),'reserved':set()}
with gzip.open(base/'csd_stage_a_20261126/full_v2/PRIVATE/cohort.csv.gz','rt',encoding='utf8') as f:
    for row in csv.DictReader(f):
        if row['audit_partition'] in d:
            assert row['subject_id'].strip()
            d[row['audit_partition']].add(row['subject_id'])
assert all(d.values()) and not d['development'].intersection(d['reserved'])
sizes={k:len(v) for k,v in d.items()}
sizes.update(subject_overlap=len(d['development']&d['reserved']),group='entire MIMIC audit registry before model eligibility filters')
(H/'partition.json').write_text(json.dumps(sizes,indent=2),encoding='utf8')
print(json.dumps(sizes))
