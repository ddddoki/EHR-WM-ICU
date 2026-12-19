"""One supplementary paired refit for the only job fitted on a different backend."""
import model as m
import evaluate as ev
import numpy as np
import torch as t
import json
def run():
    seed=1205;key='B13'
    assert m.DEV=='cpu'
    before=ev.checkpoint(seed,key)['meta']
    assert before['device']=='cuda'
    new=m.P/'matched_cpu'
    new.mkdir(exist_ok=True)
    q=ev.cohort('training',seed)
    orig=m.load
    m.load=lambda part,s:q
    m.P=new
    m.train(seed,key)
    m.load=orig;m.P=new.parent
    ev.P=new
    updated=ev.checkpoint(seed,key)['meta']
    with t.no_grad():
        values=[ev.candidate(seed,key,'B',ev.cohort(n,seed)) for n in ['internal','external']]
    np.savez_compressed(m.P/'matched_B.npz',**{k:np.concatenate([z[k] for z in values]) for k in values[0]})
    prev=json.loads((m.O/'selection.json').read_text())['mean_dev']
    prev[key]+=(updated['val']-before['val'])/3
    best=min([k for k in prev if k.startswith('B')],key=prev.get)
    data=dict(old=before,new=updated,alternative_choice=best,dev=prev[key])
    print(data)
    (m.O/'device_check.json').write_text(json.dumps(data,indent=2)+'\n')
if __name__=='__main__':run()
