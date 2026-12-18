"""Post hoc controls, using identical fitted panels and selection rules. No new test split."""
from fresh import pre,P,OUT,HOME,SEEDS,EQ,load,tr,get,extract,start,checked,combine
from learn import make,Residual,strength
import extra as exp,assess as ev,torch as t,numpy as np,json
def train():
    banks={p:pre.bank(p) for p in ('old','recent')}
    pairs=[exp.build_pair(p,banks,z) for p,z in [('fit',409131),('choose',409231)]]
    exp.KINDS.update({'pair_global':'global','single_l1':'projected','level_l1':'projected'})
    meta={}
    for seed in SEEDS:
        norm=t.load(P/f'model{seed}.pt',map_location='cpu',weights_only=True)
        head=load(tr.Heads(),EQ/f'E_{seed}.pt')
        splits=[make(seed,p,head,(norm['mu'],norm['sd']))[0] for p in ('fit','choose')]
        pair=[exp.make_pair(get(p,seed),head,h,norm) for p,h in zip(('fit','choose'),pairs)]
        save={};info={}
        for k,d in [('pair_global',pair),('single_l1',[v[:3]+v[5:] for v in splits]),('level_l1',[v[:5] for v in splits])]:
            save[k],info[k]=exp.fit(seed,k,*d)
            print(seed,k,info[k]['epoch'],flush=True)
        meta[str(seed)]=info
        t.save(save,P/f'ctrl{seed}.pt')
    (OUT/'control_epochs.json').write_text(json.dumps(meta,indent=2)+'\n')
@t.no_grad()
def evaluate():
    rows=[]
    for ix,part in enumerate(['confirm',*ev.PANELS]):
        preds={};info=[]
        for seed in SEEDS:
            if part=='confirm':
                with np.load(P/f'confirm_{seed}.npz') as z:f={k:t.from_numpy(z[k]) for k in z.files}
            else:f=ev.inputs(part,seed)
            y=f['y'].numpy().astype(float)
            head=load(tr.Heads(),EQ/f'E_{seed}.pt')
            w,x,u=extract(f,head);r=strength(f)
            norm=t.load(P/f'model{seed}.pt',map_location='cpu',weights_only=True)
            x=((x-norm['mu'])/norm['sd']).clamp(-6,6)
            ck=t.load(P/f'ctrl{seed}.pt',map_location='cpu',weights_only=True)
            ck['pair_l1']=t.load(P/f'paired{seed}.pt',map_location='cpu',weights_only=True)['pair_l1']
            preds.setdefault('E',[]).append(ev.output(w.exp(),u))
            for k,st in ck.items():
                m=Residual(x.shape[1],exp.KINDS[k]);m.load_state_dict(st);m.eval()
                q=m(w,r,x)
                preds.setdefault(k,[]).append(ev.output(q,u))
                if k=='pair_l1':info.append((w,r,m.correction(x),m,u))
        n=len(y)//16
        err={k:ev.errors(np.stack(v),y,n) for k,v in preds.items()}
        err['shuffled']=ev.shifts(info,y,n,55000+ix)
        for ref,k in [('E','single_l1'),('E','level_l1'),('E','pair_global'),('single_l1','pair_l1'),('pair_global','pair_l1'),('shuffled','pair_l1'),('level_l1','pair_l1')]:
            for g,s in ev.groups.items():
                d=ev.diff(err[ref]-err[k],s)
                a=err[ref][0].mean(1)@s;b=err[k][0].mean(1)@s
                rows.append([part,ref,k,g,a,b,100*d[0]/a,*d])
                if g=='all':print(part,ref,k,round(100*d[0]/a,3),flush=True)
    ev.dump('controls',['panel','ref','method','group','mae_ref','mae_method','gain_pct','gain','lo95','hi95','gain1203','gain1204','gain1205'],rows)
if __name__=='__main__':start();train();evaluate()
