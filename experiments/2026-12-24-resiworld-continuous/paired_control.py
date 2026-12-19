"""Supplementary all-CPU training control. Fixed before comparing alternative forecasts."""
from evaluate import *
@t.no_grad()
def run():
    info=json.loads((O/'device_check.json').read_text())
    dual=info['alternative_choice']
    assert dual=='B12'
    for seed in SEEDS:
        values=[candidate(seed,dual,'B',cohort(s,seed)) for s in ['internal','external']]
        np.savez_compressed(P/f'alt_{seed}.npz',**{k:np.concatenate([v[k] for v in values]) for k in values[0]})
if __name__=='__main__':run()
