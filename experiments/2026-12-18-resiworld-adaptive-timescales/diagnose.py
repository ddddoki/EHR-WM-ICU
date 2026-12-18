"""Post hoc inference probes with fixed training checkpoints, no threshold tuning."""
from score import table,errors,estim,groups
from gates import get,extract,Gate,sparsemax,combine,checked
from prepare import P,OUT,EQ,SEEDS,TESTS,META,setup,load,tr
import numpy as np,torch as t
@t.no_grad()
def main():
    setup()
    rows=[]
    for part in TESTS:
        n=META[part][1]
        predictions={}
        for seed in SEEDS:
            f=get(part,seed)
            m=load(tr.Heads(),EQ/f'E_{seed}.pt')
            w,x,u=extract(f,m)
            _,train_x,_=extract(get('fit',seed),m)
            ck=t.load(P/f'gate{seed}.pt',map_location='cpu',weights_only=True)
            def standard(q):return ((q-ck['mu'])/ck['sd']).clamp(-6,6)
            x=standard(x);train_x=standard(train_x)
            with np.load(P/f'output_{part}_{seed}.npz') as old:
                for method in ('dense','sparse'):
                    g=Gate(x.shape[-1],method);g.load_state_dict(ck[method]);g.eval()
                    logits=w*g.log_scale.clamp(-2,2).exp()+g.offset+g.delta(x)
                    alternate=logits.softmax(-1) if method=='sparse' else sparsemax(logits*.25)
                    q=g(w,x)
                    variants={'active':q,'zero':g(w,x,t.zeros_like(q)),
                              'train_mean':g(w,x,g.delta(train_x).mean(0,keepdim=True)),
                              'alternate_map':alternate}
                    for key,v in variants.items():
                        out=combine(checked(v),u).reshape(-1,3,8).numpy()
                        if key=='active':np.testing.assert_allclose(old[method],out,atol=2e-6)
                        predictions.setdefault((method,key),[]).append(out)
        for method in ('dense','sparse'):
            err={k:errors(np.stack(v),f['y'].numpy().astype(float),n)
                 for (name,k),v in predictions.items() if name==method}
            for ctrl,ref in err.items():
                if ctrl=='active':continue
                for group,s in groups.items():
                    rows.append([part,method,ctrl,group,ref[0].mean(1)@s,err['active'][0].mean(1)@s,
                                 *estim(ref-err['active'],s)])
        print('checked',part,flush=True)
    table('diagnostics',['panel','trained','replacement','group','mae_replacement','mae_trained','gain','lo95','hi95','gain1203','gain1204','gain1205'],rows)
if __name__=='__main__':main()
