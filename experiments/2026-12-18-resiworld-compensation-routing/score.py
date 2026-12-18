"""Independent, pre-fixed group comparisons. Only evaluation sees latent group assignments."""
import csv, time, json
from panels import *
from route import route,coeff
def auc(x,y):
    neg=np.sort(x[~y]);pos=x[y]
    return (np.searchsorted(neg,pos,'left')+np.searchsorted(neg,pos,'right')).mean()/(2*len(neg))
def table(key,cols,rows):
    with (OUT/(key+'.csv')).open('w',newline='') as f:
        w=csv.writer(f,lineterminator='\n');w.writerow(cols.split());w.writerows(rows)
def ref_rows():
    p=LAST/'results'
    return {(r['panel'],r['method'],r['group']):r for name in ['controls','extra_effects']
       for r in csv.DictReader((p/(name+'.csv')).open()) if r['ref']=='E' and r['method']=='single_l1'}
def ck(seed):
    return t.load(P/f'routing{seed}.pt',map_location='cpu',weights_only=True)
@t.no_grad()
def run():
    start();tic=time.time()
    main=[];cell=[];delta=[];evidence=[];retention=[];diag=[];refs=ref_rows()
    for part in ['D','X','original','fresh','novel','confirm','weak','none']:
        x,_,_,truth=data(part)
        h=history(x);y=truth['y'].numpy().astype(float)
        n=len(y)//16
        preds={};scores=[];weights=[]
        for seed in SEEDS:
            f=inputs(part,seed)
            for k,v in truth.items():assert t.equal(f[k],v)
            model=load(tr.Heads(),EQ/f'E_{seed}.pt')
            w,z,u=extract(f,model)
            r=strength(f);state=ck(seed)
            q,p=route(w,z,r,h,state)
            # Future actions change forecasts only. Reversing order must preserve every routing weight.
            w1,z1,_=extract(dict(f,future=f['future'].flip(1),y=t.zeros_like(f['y'])),model)
            assert t.equal(w,w1) and t.equal(z,z1)
            ix=t.randperm(len(p),generator=t.Generator().manual_seed(1600+seed))[:73]
            q1,p1=route(w1[ix],z1[ix],r[ix],tuple(v[ix] for v in h),state)
            t.testing.assert_close(p[ix],p1,atol=3e-6,rtol=3e-6)
            for k in q:
                t.testing.assert_close(q[k][ix],q1[k],atol=3e-6,rtol=3e-6)
                preds.setdefault(k,[]).append(ev.output(q[k],u))
            scores.append(p.numpy().ravel());weights.append(q['aware'].numpy())
            w2,_,u2=extract(f,load(tr.Heads(),EQ/f'D0_45_{seed}.pt'))
            preds.setdefault('direct45',[]).append(ev.output(w2.exp(),u2))
            preds.setdefault('GRU',[]).append(f['GRU'].numpy())
        e={k:ev.errors(np.stack(b),y,n) for k,b in preds.items()}
        if part=='none':
            for k in q:np.testing.assert_array_equal(e[k],e['E'])
        for k,b in e.items():
            for i,(fb,timing,noise,cv) in enumerate(pre.DESIGN):
                cell.append([part,k,i,fb,timing,noise,cv,n,*b[:,i].mean(1)])
        s=np.stack(scores);m=s.mean(0)
        v=np.repeat(np.array([a>0 for a,_,_,_ in pre.DESIGN]),n)
        sd=np.repeat(np.array([x for _,_,x,_ in pre.DESIGN]),n)
        for lab,mask in [('all',np.ones_like(v)),('low',sd<.4),('high',sd>.4)]:
            diag.append([part,lab,mask.sum(),auc(m[mask],v[mask]),m[mask&v].mean(),m[mask&~v].mean(),
                         (m[mask&v]>.5).mean(),(m[mask&~v]>.5).mean()])
        wa=np.stack(weights)
        def agg(values,scale):return values.reshape(3,16,n).mean((0,2))@scale
        for g,scale in ev.groups.items():
            obs={k:b.mean(2)@scale for k,b in e.items()}
            for k,b in obs.items():main.append([part,g,k,int(n*(scale>0).sum()),*b])
            if part not in NEW:
                ref=refs[part,'single_l1',g]
                np.testing.assert_allclose([obs['E'][0],obs['single_l1'][0]],[float(ref['mae_ref']),float(ref['mae_method'])],rtol=0,atol=1e-7)
            pairs=[(k,'aware') for k in e if k!='aware']+[('E',k) for k in e if k not in ('E','aware')]+[('shrink_l1','gated_l1')]
            for j,k in pairs:
                vals=ev.diff(e[j]-e[k],scale)
                delta.append([part,g,j,k,obs[j][0],obs[k][0],100*vals[0]/obs[j][0],*vals])
            den=obs['E'][0]-obs['single_l1'][0];num=obs['E'][0]-obs['aware'][0]
            retention.append([part,g,den,num,100*num/den if den>1e-10 else '',*ev.diff(.2*e['E']+.8*e['single_l1']-e['aware'],scale)])
            a=np.maximum(0,np.minimum(1,4*(s-.5)));b=np.maximum(0,np.minimum(1,4*(.5-s)))
            evidence.append([part,g,*[agg(v,scale) for v in [s,a,b,1-a-b,(wa>1e-7).sum(2),*wa.transpose(2,0,1)]]])
            if g in ('all','linear','feedback'):
                print(part,g,'E / L1 / aware',*[round(obs[k][0],6) for k in ['E','single_l1','aware']],
                    'gain pct',round(num/obs['E'][0]*100,3),'AUC',round(auc(m,v),3),flush=True)
        print('time',round(time.time()-tic,2),flush=True)
    table('mae','panel group method n mae seed1203 seed1204 seed1205',main)
    table('cells','panel method index feedback timing sd cv n mae seed1203 seed1204 seed1205',cell)
    table('effects','panel group ref method base candidate gain_pct gain lo95 hi95 gain1203 gain1204 gain1205',delta)
    table('retention','panel group prior_gain new_gain retained_pct margin80 lo95 hi95 margin1203 margin1204 margin1205',retention)
    table('routing','panel group score active_component passive_component replay_component active_paths direct min10 min45 min90',evidence)
    table('diagnostic','panel group n auc score_feedback score_passive tpr fpr',diag)
    print('score complete',flush=True)
if __name__=='__main__':run()
