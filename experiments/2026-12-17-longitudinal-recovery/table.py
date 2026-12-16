import csv,json
from pathlib import Path
h=Path(__file__).resolve().parent
with (h/'scorecard.csv').open('w',newline='',encoding='utf8') as f:
    w=csv.writer(f,lineterminator='\n')
    w.writerow(['model','analysis','matched_concordance','matched_lower','matched_upper','AUROC','AP','Brier'])
    for file in ['results','response_only']:
        d=json.loads((h/(file+'.json')).read_text())
        primary=file=='results'
        pair=(d['paired']['matched'] if primary else d['paired'])['models']
        for k,v in (d['overall']['models'] if primary else d['overall']).items():
            if primary or k.startswith('only_'):
                w.writerow([k,'main' if primary else 'posthoc',*pair[k],v['auc'],v['ap'],v['brier']])
