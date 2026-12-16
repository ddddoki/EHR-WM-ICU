"""Post hoc validation on a fresh sample. Same posterior for trajectories and contrasts."""
import json
import sweep as s
s.t.set_num_threads(3)
original=s.forecast
def contrasts(par):
    a,b,c=original(par).chunk(3,1)
    return s.t.cat([a-b,a-c,b-c],1)
def evaluate(fun):
    s.forecast=fun
    keys,m=s.run(161227,16384)
    return {k:s.summarize(v,16384) for k,v in zip(keys,m)}
if __name__=='__main__':
    raw=evaluate(original)
    delta=evaluate(contrasts)
    rows=[]
    for key,q in raw.items():
        d=delta[key]
        assert q['acc']==d['acc'] and q['gain']==d['gain']
        row=dict(zip(['n','dt','cv','sd','proxy'],key))
        row.update(region=s.classify(q),error=q['error'],per_plan=[q[m] for m in ['withdraw','taper','restore']],contrast=d['error'],
            withdrawal_vs_taper=d['withdraw'],withdrawal_vs_restore=d['taper'],
            taper_vs_restore=d['restore'],contrast_benefit=d['benefit'])
        rows.append(row)
    (s.H/'contrast.json').write_text(json.dumps(dict(seeds=[161227],patients=16384,cells=rows),allow_nan=False))
    print('DONE')
