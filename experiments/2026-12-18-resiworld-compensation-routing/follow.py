"""Locked repeat study. Follow-up selected on legacy panels, then evaluated on Y and R."""
from shape import *
from shape import feature,fea,Head,evaluate,objective,VARIANTS
from unseen import FINAL
def matched_head():
    raw=[data(k) for k in ['fit','choose']]
    hs=[history(v[0]) for v in raw]
    for seed in SEEDS:
        frozen=load(tr.Heads(),EQ/f'E_{seed}.pt')
        state=ck(seed)
        fa=[feature(inputs(k,seed),h,frozen,state) for k,h in zip(['fit','choose'],hs)]
        terms=[make(seed,k,frozen,state['norm'])[0][5:] for k in ['fit','choose']]
        s=norm(fea(fa[0],'plain'))
        ds=[(a[0],a[1],Z(fea(a,'plain'),s),*targ) for a,targ in zip(fa,terms)]
        def target(m,w,r,x,u,y):
            return (combine(m(w,r,x),u)-y).abs().mean(1,True).mean()
        t.manual_seed(seed);m=Head(ds[0][2].size(1))
        saved,info=fit(seed,m,target,*ds)
        t.save({'st':s,'net':saved},P/f'no_score{seed}.pt')
        info.update({'seed':seed,'hash':{k:tr.sha(HERE/k) for k in ['follow.py','unseen.py','FOLLOWUP.md']}})
        (OUT/f'ablate{seed}.json').write_text(json.dumps(info,indent=2)+'\n')
        print(seed,'no_score',info['epoch'],flush=True)
@t.no_grad()
def prediction(f,h,model,seed):
    q,u=evaluate(f,h,seed,model)
    a=feature(f,h,model,ck(seed))
    st=t.load(P/f'no_score{seed}.pt',map_location='cpu',weights_only=True)
    x=Z(fea(a,'plain'),st['st'])
    net=Head(x.size(1));net.load_state_dict(st['net']);net.eval()
    q['no_score']=net(a[0],a[1],x)
    p=a[5];b=combine(q['E'],a[4])[:,3:].mean(1,True)
    att=((.90-b)/.65).clamp(0,1)
    c=(.5+p-att).clamp(0,1)
    q['innovation']=c*q['joint']+(1-c)*q['balanced']
    q['half']=.5*(q['joint']+q['balanced'])
    out={k:q[k] for k in ['E','single_l1','aware',*VARIANTS,'no_score','innovation','half']}
    if not a[1].any():
        for k,d in out.items():
            t.testing.assert_close(d,out['E'],atol=2e-7,rtol=0)
            out[k]=out['E']
    return out,u,p
@t.no_grad()
def analysis():
    NEW.update(FINAL)
    base=ref_rows()
    det=[];rows=[];est=[];ret=[];aucrows=[];wrows=[];tic=time.time()
    for part in [*FINAL,'D','X','original','confirm','fresh','novel','weak','none']:
        x,_,_,truth=data(part);h=history(x)
        y=truth['y'].numpy().astype(float);n=len(y)//16;preds={};scores=[];weights=[]
        for seed in SEEDS:
            f=inputs(part,seed)
            for k,v in truth.items():assert t.equal(f[k],v)
            model=load(tr.Heads(),EQ/f'E_{seed}.pt')
            q,u,p=prediction(f,h,model,seed)
            ix=t.randperm(len(p),generator=t.Generator().manual_seed(7200+seed))[:128]
            alt={k:v[ix] for k,v in f.items()}
            alt['future']=alt['future'].flip(1);alt['y']=t.zeros_like(alt['y'])
            qa,_,pa=prediction(alt,tuple(v[ix] for v in h),model,seed)
            t.testing.assert_close(p[ix],pa,atol=4e-6,rtol=4e-6)
            for k,v in q.items():
                t.testing.assert_close(v[ix],qa[k],atol=5e-6,rtol=5e-6)
                preds.setdefault(k,[]).append(ev.output(v,u))
            weights.append(q['factual'].numpy());scores.append(p.numpy().ravel())
            w2,_,u2=extract(f,load(tr.Heads(),EQ/f'D0_45_{seed}.pt'))
            preds.setdefault('direct45',[]).append(ev.output(w2.exp(),u2))
            preds.setdefault('GRU',[]).append(f['GRU'].numpy())
        e={k:ev.errors(np.stack(b),y,n) for k,b in preds.items()}
        if part=='none':
            for k in q:np.testing.assert_array_equal(e[k],e['E'])
        for k,b in e.items():
            for j,(fb,tm,sd,cv) in enumerate(pre.DESIGN):
                det.append([part,k,j,fb,tm,sd,cv,n,*b[:,j].mean(1)])
        labels=np.repeat([v[0]>0 for v in pre.DESIGN],n)
        p=np.mean(scores,0)
        aucrows.append([part,auc(p,labels),*map(lambda v:auc(v,labels),scores)])
        wa=np.stack(weights).reshape(3,16,n,4)
        for g,s in ev.groups.items():
            obs={k:b.mean(2)@s for k,b in e.items()}
            if part not in NEW:
                z=base[part,'single_l1',g]
                np.testing.assert_allclose([obs['E'][0],obs['single_l1'][0]],[float(z['mae_ref']),float(z['mae_method'])],atol=1e-7,rtol=0)
            wrows.append([part,g,(wa>1e-7).sum(-1).mean((0,2))@s,*(s@wa.mean((0,2)))])
            for k,b in obs.items():rows.append([part,g,k,int(n*(s>0).sum()),*b])
            pairs=[(k,'factual') for k in e if k!='factual']+[('E',k) for k in e if k not in ['E','factual']]
            for j,k in pairs:
                vv=ev.diff(e[j]-e[k],s)
                est.append([part,g,j,k,obs[j][0],obs[k][0],100*vv[0]/obs[j][0],*vv])
            den=obs['E'][0]-obs['single_l1'][0];num=obs['E'][0]-obs['factual'][0]
            ret.append([part,g,den,num,100*num/den if den>1e-10 else '',*ev.diff(.2*e['E']+.8*e['single_l1']-e['factual'],s)])
        print('elapsed',round(time.time()-tic,1),part,'evidence AUC',round(auc(p,labels),4),flush=True)
        for k in ['single_l1','factual','no_score','innovation','half','GRU','direct45']:
            print(part,k,*[round(100*ev.diff(e['E']-e[k],s)[0]/(e['E'][0].mean(1)@s),3) for g,s in ev.groups.items() if g in ['all','linear','feedback','feedback_low','feedback_high','linear_low','linear_high']],flush=True)
    table('final_mae','panel group method n mae seed1203 seed1204 seed1205',rows)
    table('final_cells','panel method index feedback timing sd cv n mae seed1203 seed1204 seed1205',det)
    table('final_effects','panel group ref method base candidate gain_pct gain lo95 hi95 gain1203 gain1204 gain1205',est)
    table('final_retention','panel group prior_gain new_gain retained_pct margin80 lo95 hi95 margin1203 margin1204 margin1205',ret)
    table('final_auc','panel auc seed1203 seed1204 seed1205',aucrows)
    table('final_weights','panel group active_paths direct min10 min45 min90',wrows)
    print('complete',flush=True)
if __name__=='__main__':
    start();matched_head();analysis()
