from bdata import *
testgpu()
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
def neural(sim,models,encoder,seed):
 X,x,u,tick,prefix,b,h,rate=sim
 p=encode(encoder,X)
 ll,shuffled=replay(h,rate)
 raw=forward(models,X,x,p,ll,u)
 result=predict(raw,x,u,tick,prefix,False)
 pts={k:pair(v) for k,v in result.items() if k not in ('bdelta','no_replay_direct','neither_direct')}
 # Recompute innovations and online weights after replacing historical scores.
 mu,w,_,_,_,_=raw[1][0]
 prior=raw[2][3][:,0]
 for key,s in [('off',t.zeros_like(ll)),('shuffled',shuffled)]:
  alt=(prior.log()+s).softmax(1)
  tmp=[I.update(models,x,a,dict(map60=prefix,chart60=tick),[v[0],alt,*v[2:]]) for a,v in zip(u.unbind(1),raw[1])]
  for out,lab in [('rw_online',key),('same_no_path',key+'_no_online')]:
   pts[lab]=pair(15*t.stack([q[0][out] for q in tmp],1))
  if key=='off':
   pts['replay_shift']=pair(15*t.stack([q[0]['rw'] for q in tmp],1))
 pts.pop('replay_shift')
 return pts
def select(full,target,pid,n):
 w=weights(pid)
 return min((float((loss(v,target)*w).sum()),k) for k,v in full.items() if k[0]=='k' and len(k)==n+1)[1]
def risk(v,b,q,pid):
 # Average per patient, then fractional allocation at the weighted median.
 a=loss(v,b);w=weights(pid).double()
 ix=q.argsort(stable=True)
 c=w[ix].cumsum(0);sel=(.5-c+w[ix]).clamp_min(0).minimum(w[ix])
 return float((sel*a[ix]).sum()/sel.sum())
def run():
 src=panel();ii,X0,x0,ll,a,pid,tick=src
 dev=caldata()
 print('B test parameters',len(ii),len(dev[0]),flush=True)
 nets=[]
 for seed in I.m.SEEDS:
  enc=backbone(seed)
  # Numerical comparison with CPU-bfloat16 states originally cached.
  diff=(encode(enc,X0[:128])-I.representation('mimic',ii[:128],seed)).abs()
  assert diff.mean()<.04 and diff.max()<.8
  log('encoder checked',seed,float(diff.mean()))
  nets.append((cuda(I.load(seed)),enc,seed))
 selection=[]
 for regime in ['stable','drift','independent','ood']:
  _,x,u,tick,prefix,b,h,rate=synth(dev,regime,8819)
  ab,*_=analytic(h,rate,u,tick,prefix)
  selection.append((ab,b))
 val={k:t.cat([q[0][k] for q in selection],1) for k in ab};truthval=t.cat([q[1] for q in selection],1)
 single=select(val,truthval,dev[5],1);two=select(val,truthval,dev[5],2)
 log('frozen validation',single,two)
 def name(k):return '+'.join(str([0,10,45,90][int(z)]) for z in k[1:])
 (O/'B_choice.json').write_text(json.dumps(dict(single=name(single),dual=name(two),n=len(dev[0]),sha=I.hashes),indent=2))
 table=[];seedrows=[];sel=[];track={};inter=[];pmain=[];zmain=[]
 for regime in ['stable','independent','drift','ood','clean']:
  log('B starting',regime)
  sim=synth(src,regime,661931)
  X,x,u,tick,prefix,b,h,rate=sim
  ab,w,dis=analytic(h,rate,u,tick,prefix)
  ab.update(best_one=ab[single],best_dual=ab[two])
  pop,slope=fixed(x,u,tick,prefix)
  ab.update(population=pair(pop),slope=pair(slope))
  ns=[]
  for models,enc,seed in nets:
   v=neural(sim,models,enc,seed)
   ns.append(v)
   seedrows+=stats('b',regime,pid,{k:v[k] for k in ['rw','gru','ehr','off','anchor']},b,seed=seed)[0]
   log(regime,seed,'scored')
  preds=avg(ns);preds.update(ab)
  rr,sc=stats('b',regime,pid,preds,b,keys=['rw','slope','best_dual','off','bank','ehr','no_history_fit'])
  for ref,other in [('off','rw'),('shuffled','rw'),('no_online','rw'),('off_no_online','no_online'),('no_history_fit','bank'),('equal_fit','bank'),('best_dual','bank'),('best_one','bank')]:
   track[regime,ref,other]=sc[ref]-sc[other]
  for key in ['rw','slope','bank','best_dual','off','ehr','gru','anchor','no_history_fit']:
   log(regime,key,round(sc[key].mean(),6))
  for k in ['bank','rw','slope']:
   for v,q in [('variance',dis),('low_dose',a[:,1,0]),('history_sd',h.std(1)),('all',None)]:
    sel.append(dict(regime=regime,model=k,sort=v,mae=risk(preds[k],b,q,pid) if q is not None else sc[k].mean()))
  if regime!='clean':pmain.append(preds);zmain.append(b)
  table+=rr
  save('B_ensemble',table);save('B_seeds',seedrows);save('B_risk',sel)
 rr,_=stats('b','pooled',pid,{k:t.cat([q[k] for q in pmain],1) for k in pmain[0]},t.cat(zmain,1),keys=['rw','slope','best_dual','off','bank','ehr','no_history_fit'])
 save('B_ensemble',rr+table)
 n=len(np.unique(pid))
 bs=np.random.default_rng(9821).multinomial(n,np.full(n,1/n),size=5000).astype(float)/n
 for (regime,ref,m),v in track.items():
  if regime!='stable':continue
  d=v-track['independent',ref,m]
  lo,hi=np.quantile(bs@d,[.025,.975])
  inter.append(dict(reference=ref,model=m,stable=v.mean(),independent=track['independent',ref,m].mean(),interaction=d.mean(),lo=lo,hi=hi))
 save('B_interaction',inter)
 log('B COMPLETE')
run()
