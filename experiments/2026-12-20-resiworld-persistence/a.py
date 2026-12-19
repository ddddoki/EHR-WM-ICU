from core import *
testgpu()
def run(dev):
 ii,X,x,ll,a,pid,tick=caldata() if dev else panel()
 u=truth.plans(a)
 np.testing.assert_array_equal(arr(u[:,:,:2]),np.repeat(arr(a[:,:2])[:,None],3,1))
 alt=a.clone();alt[:,2:]=99;assert t.equal(u,truth.plans(alt))
 cases=list(truth.generate(x,a,tick,I.m.noise_scale(x),seed=90017 if dev else 121889))[:4]
 rows=[];seedrows=[];strata=[];bundle={};sums=[];v=[];z=[];signrows=[]
 for seed in I.m.SEEDS:
  log('A dev',dev,'seed',seed,'n',len(ii))
  raw=forward(cuda(I.load(seed)),X,x,I.representation('mimic',ii,seed),ll,u)
  for key,prefix,target in cases:
   y=predict(raw,x,u,tick,prefix)
   w={k:pair(s) for k,s in y.items() if k!='bdelta'}
   bundle.setdefault(key,[]).append(w)
   if not dev:
    seedrows+=stats('a',key,pid,{k:w[k] for k in ('rw','gru','ehr','positive','anchor')},pair(target)*15,seed=seed)[0]
 for key,prefix,target in cases:
  y=avg(bundle[key]);b=pair(target)*15
  if dev:v.append(y['rw']);z.append(b);continue
  p,q=fixed(x,u,tick,prefix)
  y.update(population=pair(p),slope=pair(q),scaled=y['rw']*scale)
  assert (pair(target[:,[0,0,0]])==0).all()
  assert (pair(target)[:,:5]+pair(target[:,[1,0,2]])[:,:5]).abs().max()==0
  archive=np.load(F/'private'/(key+'.npz'))
  np.testing.assert_array_equal(archive['pid'],pid)
  np.testing.assert_allclose(arr(b),archive['target'].reshape(len(ii),15),atol=3e-5)
  for model,m0 in [('rw','rw_online'),('gru','gru_adapt'),('ehr','ehr_adapt')]:
   err=abs(arr(y[model])-archive[m0].mean(0).reshape(len(ii),15))
   log(key,model,'vs historic (mean,max)',err.mean(),err.max())
   assert err.mean()<.004 and err.max()<.15
  rows+=stats('a',key,pid,y,b)[0]
  sums.append((y,b))
  wt=weights(pid).double()
  for label,slot in [('all',slice(None)),('hold-taper',slice(0,5)),('hold-stop',slice(5,10)),('taper-stop',slice(10,15))]+[(str(m),slice(i,None,5)) for i,m in enumerate(range(120,241,30))]:
   for cut in [0.,1.]:
    masked=(b[:,slot].abs()>=cut)&(b[:,slot]!=0)
    norm=(masked*wt[:,None]).sum()
    if not norm:continue
    mean=lambda a:float((a[:,slot]*wt[:,None]*masked).sum()/norm)
    for m in ['rw','slope','positive','anchor','gru','ehr','scaled','direct','shared','prior','history','sensitivity','online_weight']:
     current,alt=(y['rw'],y['minus_'+m]) if 'minus_'+m in y else (y[m],y['rw'])
     signrows.append(dict(regime=key,subset=label,threshold=cut,model_or_term=m,mae=mean(abs(current-b)),correct=mean((current*b)>0),introduces=mean((current*b<0)&(alt*b>0)),fixes=mean((current*b>0)&(alt*b<0)),delta_if_removed=mean(abs(alt-b)-abs(current-b))))
 if dev:return weighted_scale(v,z,pid)
 yy={k:t.cat([q[k] for q,_ in sums],1) for k in sums[0][0]};bb=t.cat([a for _,a in sums],1)
 joint,_=stats('a','pooled',pid,yy,bb)
 for row in joint:
  if row['model'] in ['rw','ehr','gru','positive','anchor','scaled','slope','population','to_direct','minus_direct','minus_shared']:log(row['model'],row['mae'])
  if row['model'] in ['rw','slope','population']:assert abs(row['mae']-dict(rw=1.17959,slope=.91617,population=.91729)[row['model']])<.003
 save('A_ensemble',joint+rows);save('A_seeds',seedrows);save('A_flips',signrows)
 (O/'A_meta.json').write_text(json.dumps(dict(scale=scale,sha=I.hashes),indent=2))
def guard(site):
 ii,index,X,x,ll,a,pid,c=I.data(site)
 # Same recorded future doses for every method. Anchor each candidate at hold.
 u=t.stack([truth.plans(a)[:,0],a],1)
 preds=[]
 for seed in I.m.SEEDS:
  raw=forward(cuda(I.load(seed)),X,x,I.representation(site,ii,seed),ll,u)
  y=predict(raw,x,u,c['chart60'],c['map60'])
  pop,slope=fixed(x,u,c['chart60'],c['map60'])
  y['scaled']=y['rw'][:,0:1]+scale*(y['rw']-y['rw'][:,0:1])
  for k,v in [('pop_hybrid',pop),('slope_hybrid',slope)]:y[k]=y['rw'][:,0:1]+v-v[:,0:1]
  preds.append({k:v[:,1]/15 for k,v in y.items() if k in ['rw','positive','anchor','scaled','pop_hybrid','slope_hybrid','gru','ehr','no_online']})
  log(site,seed,'guard')
 res={k:arr(v) for k,v in avg(preds).items()}
 if site=='eicu':
  np.savez_compressed(P/'external_guard.npz',**res,index=ii)
 else:
  v=np.load(I.A/'events.npz')['y'][ii,3:]
  mask=np.isfinite(v)
  score={k:T(np.nanmean(abs(v-q),1)[:,None]*15) for k,q in res.items()}
  rows,_=stats('a',site,pid,score,T(np.zeros((len(v),1))))
  save('A_mimic',[{k:r[k] for k in r if k not in ['sign','magnitude','opposite','abs_pred','abs_truth']} for r in rows])
scale=run(True);log('dev multiplier',scale)
run(False)
for site in ['mimic','eicu']:guard(site)
log('A COMPLETE')
