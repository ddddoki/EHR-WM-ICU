"""Run on the clinical fit's device after checkpoint selection on development data."""
from clinical import *
def analytic(h,rate,u,tick,prefix):
 # Full response along the history under a bank of 16 unit-gain linear filters.
 n=len(rate);grid=T([0.,10.,45.,90.]).double().repeat_interleave(4)
 tau=T([15.,30.,60.,120.]).double().repeat(4)
 def kernel(lag):
  l=lag.double().clamp_min(0)[...,None]
  return 1-(tau*(-l/tau).exp()-grid*(-l/grid.clamp_min(.01)).exp())/(tau-grid)
 delta=t.diff(rate,dim=1)*5.207179
 slots=T(range(48))
 hist= t.einsum('nl,hli->nhi',delta,kernel((slots[:,None]-slots[None,1:])*30))
 wake=t.cat([delta,t.diff(u[:,0,:2,0].double().clamp(0,15).log1p(),dim=1,prepend=rate[:,[-1]])*5.207179],1)
 first=t.einsum('nl,nhli->nhi',wake,kernel(tick.nan_to_num()[:,:,None]+T(range(46,-3,-1))*30))
 # At the index the dose is reset before the next time interval. The last
 # recorded jump at zero and the new first action sum to the net change.
 ctrl=t.diff(u[:,:,2:,0].double().clamp(0,15).log1p(),dim=2,prepend=u[:,:,1:2,0].double().clamp(0,15).log1p())*5.207179
 lab=t.einsum('npl,hli->nphi',ctrl,kernel(30*(T(range(2,7))[:,None]-T(range(6)))))
 diff=(lab[:,[0,0,1]]-lab[:,[1,2,2]]).reshape(n,15,16)
 dictionary={}; sigma=(t.diff(h,dim=1).std(1)/1.4142).clamp(1,22).double()
 def fit(y,x,mask):
  # Eliminate the constant pressure intercept. Integrate the normal gain prior.
  def center(z):
   return mask*(z-(z*mask).sum(1,True)/mask.sum(1,True))
  v=center(y[:,:,None]);m=center(x)
  precision=(m*m).sum(1)/sigma[:,None].square()+4
  b=(m*v).sum(1)/sigma[:,None].square()+4
  gain=(b/precision).clamp_min(0)
  return (.5*b.square()/precision-.5*precision.log()),gain
 mask=t.cat([t.ones_like(h),tick.isfinite()],1).double()[:,:,None]
 y=t.cat([h,15*prefix.nan_to_num()],1).double()
 score,g=fit(y,t.cat([hist,first],1),mask)
 past,gp=fit(h.double(),hist,mask[:,:48])
 now,gn=fit(y[:,47:],t.cat([hist[:,47:],first],1),mask[:,47:])
 profiles=diff*g[:,None,:]
 def pred(s,pr):
  return (pr*s.softmax(1)[:,None,:]).sum(2)
 for k in [1,2,4]:
  for v in combinations(range(4),k):
   key='k'+''.join(map(str,v))
   idx=[4*r+a for r in v for a in range(4)]
   dictionary[key]=pred(score[:,idx],profiles[:,:,idx])
 dictionary['bank']=dictionary['k0123']
 dictionary['no_history_fit']=pred(now,diff*gn[:,None,:])
 dictionary['history_only']=pred(past,diff*gp[:,None,:])
 dictionary['equal_fit']=profiles.mean(-1)
 dictionary['equal_fixed']=diff.mean(-1)
 weights=score.softmax(1)
 disagreement=(weights[:,None,:]*(profiles-dictionary['bank'][:,:,None]).square()).sum(2)
 return dictionary,weights.reshape(n,4,4).sum(2),disagreement.mean(1)

def bundle(label,seed):
    g,k=label.split('_')
    saved=I.state(loc/f'{seed}_{label}.pt')
    h=(Uniform if k=='uniform' else tr.Head)(len(saved['mean'])).cuda()
    h.load_state_dict(saved['head'])
    return h.eval(),cuda(saved['update']),cuda(saved['mean']),cuda(saved['sd'])
def evaluate_all(nets,x,p,u,ll,obs):
    gate=lam(x)
    for g in choices:
        d=mats(x,u,p,g)
        feats=d['f']
        for label,(head,st,mean,sd) in nets.items():
            gp,kind=label.split('_')
            if gp!=g:continue
            d['f']=((feats-mean)/sd).clamp(-5,5)
            d['g0']=t.full_like(d['g0'],I.GAIN)
            hist(d,ll,gate,kind,g)
            y,mu,w,var=apply(d,head,st,x,u,ll,gate,obs,kind,g)
            a=I.mix(w,mu[:,:,3:])
            if kind!='uniform':
                z=update_inputs(x,u,mu,w,obs,g,kind)
                _,dw=I.bridge.read(z,st)
                w=w+dw
            b=I.mix(w,(mu[:,:,3:]-I.mix(w,mu[:,:,3:])[:,None]).square())
            anchor=I.mix(w,d['resp'][:,:,3:])*I.GAIN
            yield label,y,var[:,3:]+b,anchor
            # Before looking at test outcomes, also expose a non-centred
            # historical coefficient to every scale family. This survives a
            # single repeated kernel (the centred adjustment cancels there).
            if kind=='prior':
                lam0,adj=gate
                yield g+'_shared',y+lam0*adj*anchor,var[:,3:]+b,(1+lam0*adj)*anchor
def eval_clin(seed,nets,site):
    if site=='mimic':
        e=np.load(I.A/'events.npz');c=np.load(I.L/'private/timecheck.npz')
        idx=np.flatnonzero(e['part']>0)
        x=T(e['x'][idx]);ll=T(np.load(I.B/'private/evidence.npz')['full'][idx])
    else:
        e=np.load(I.E);c=np.load(I.L/'private/eicu_time.npz')
        idx=np.arange(len(e['a']));x=T(e['x'][:,:,[1,9,10,11,12,17,18,19,33]]);ll=T(e['ll'])
    obs={k:T(c[k][idx]) for k in ('map60','chart60')}
    p=I.representation(site,idx,seed)
    a=T(e['a'][idx]);hold=a.clone()
    if site=='mimic':hold[:,:2]=T(c['a60'][idx])
    hold[:,2:]=hold[:,1:2].clone()
    assert t.isfinite(hold).all()
    # Additional joint vs isolated action comparison. This suffix is used only
    # for retrospective input sensitivity, never for the prospective model.
    isolated=a.clone();isolated[:,2:,1]=a[:,1:2,1]
    for target,act in [('hold',hold),('record',a),('isolate',isolated)]:
        if target=='isolate':
            sub={k:v for k,v in nets.items() if k in ['0123_auto','0123_replay','0123_prior','0123_both']}
        else:sub=nets
        pred={};v={}
        for name,y,var,_ in evaluate_all(sub,x,p,act,ll,obs):
            pred[name]=arr(y);v[name]=arr(var)
        np.savez(loc/f'{site}_{target}_{seed}.npz',**pred)
        if target=='hold':np.savez(loc/f'{site}_var_{seed}.npz',**v)
        log(site,seed,target,len(pred))
def eval_sim(seed,nets):
    src=panel();pid=src[5]
    enc=backbone(seed)
    orig=cuda(I.load(seed))
    for regime in ['stable','independent','drift','ood','clean']:
        if (loc/f'sim_{regime}_{seed}.npz').is_file():continue
        X,x,u,tick,prefix,b,h,rate=synth(src,regime,661931)
        p=encode(enc,X);ll,_=replay(h,rate)
        raw=forward(orig,X,x,p,ll,u)
        ref=predict(raw,x,u,tick,prefix,False)
        r={k:arr(pair(ref[k])) for k in ['rw','gru','ehr','anchor']}
        if seed==1203:
            bank,_,_=analytic(h,rate,u,tick,prefix)
            r.update({k:arr(bank[k]) for k in ('bank','k2','k13','no_history_fit')})
        obs={'map60':prefix,'chart60':tick}
        variants={}
        for act in u.unbind(1):
            for name,y,var,an in evaluate_all(nets,x,p,act,ll,obs):
                variants.setdefault(name,[]).append(15*y)
                variants.setdefault('anchored_'+name,[]).append(15*an)
        for key,ls in variants.items():r[key]=arr(pair(t.stack(ls,1)))
        np.savez(loc/f'sim_{regime}_{seed}.npz',**r,truth=arr(b),patient=pid)
        log('sim',seed,regime,'scored')
@t.no_grad()
def work(seed):
    reports=json.loads((H/'results'/f'train{seed}.json').read_text())
    assert len(reports)==34,len(reports)
    nets={q['label']:bundle(q['label'],seed) for q in reports}
    for site in ['mimic','eicu']:
        if not (loc/f'{site}_isolate_{seed}.npz').exists():eval_clin(seed,nets,site)
    eval_sim(seed,nets)
if __name__=='__main__':work(int(sys.argv[1]))
