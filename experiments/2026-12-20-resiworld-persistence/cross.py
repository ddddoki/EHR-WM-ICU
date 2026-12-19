from core import *
testgpu()
def grid(ii,X,x,ll,a,pid,tick,dev):
 u=truth.plans(a)
 cases=list(truth.generate(x,a,tick,I.m.noise_scale(x),seed=90017 if dev else 121889))[:4]
 combos=list(combinations(range(4),1))+list(combinations(range(4),2))
 k=filterkernel(30*(T([4,5,6,7,8])[:,None]-T(range(8))))
 d=t.diff(u[:,:,:,0].double().clamp(0,15).log1p(),dim=2,prepend=x[:,None,-1:,1].clamp(0,15).double().log1p().expand(-1,3,1))*5.207179
 inc=t.einsum('npl,hli->nphi',d,k)
 y=[];z=[]
 for name,pre,target in cases:
  pop,sl=fixed(x,u,tick,pre)
  row={'pop':pair(pop),'slope':pair(sl)}
  for combo in combos:row['tau'+''.join(map(str,combo))]=pair(inc[:,:,:,list(combo)].mean(3))
  y.append(row);z.append(pair(target)*15)
 for seed in I.m.SEEDS:
  raw=forward(cuda(I.load(seed)),X,x,I.representation('mimic',ii,seed),ll,u)
  for j,(_,pre,_) in enumerate(cases):
   q=predict(raw,x,u,tick,pre)
   for v in ['rw','anchor','fixed_tau_patient','prior_patient','positive','gru','ehr']:
    y[j][v]=y[j].get(v,0.)+pair(q[v])/len(I.m.SEEDS)
 return y,z
dev=caldata()
v,z=grid(*dev,True)
scales={k:weighted_scale([a[k] for a in v],z,dev[5]) for k in v[0]}
def val(k):return np.mean([float((weights(dev[5])*loss(x[k]*scales[k],b)).sum()) for x,b in zip(v,z)])
k1=min([k for k in scales if k.startswith('tau') and len(k)==4],key=val)
k2=min([k for k in scales if k.startswith('tau') and len(k)==5],key=val)
best=min(['pop','slope',k1,k2],key=val)
log('controls selected',k1,k2,best,scales)
(O/'C_dev.json').write_text(json.dumps(dict(scales=scales,single=k1,dual=k2,best=best,scores={k:val(k) for k in scales}),indent=2))
src=panel()
q,z=grid(*src,False)
y={k:t.cat([x[k] for x in q],1) for k in q[0]}
pred={**y,**{'cal_'+k:v*scales[k] for k,v in y.items()}}
rows,_=stats('a','pooled',src[5],pred,t.cat(z,1),keys=['anchor','cal_anchor','cal_'+best,'cal_slope','cal_pop'])
save('C_ensemble',rows)
log('extras done')
def guard(site):
 ii,index,X,x,ll,a,pid,c=I.data(site)
 # Same recorded future doses for every method. Anchor each candidate at hold.
 u=t.stack([truth.plans(a)[:,0],a],1);u[:,0,:,1]=a[:,:,1]
 preds=[]
 for seed in I.m.SEEDS:
  raw=forward(cuda(I.load(seed)),X,x,I.representation(site,ii,seed),ll,u)
  y=predict(raw,x,u,c['chart60'],c['map60'])
  pop,slope=fixed(x,u,c['chart60'],c['map60'])
  y['cal_anchor']=y['rw'][:,0:1]+scales['anchor']*(y['anchor']-y['anchor'][:,0:1]); y['scaled']=y['rw'][:,0:1]+scale*(y['rw']-y['rw'][:,0:1])
  for k,v in [('pop_hybrid',pop),('slope_hybrid',slope)]:y[k]=y['rw'][:,0:1]+v-v[:,0:1]
  preds.append({k:v[:,1]/15 for k,v in y.items() if k in ['rw','positive','anchor','cal_anchor','scaled','pop_hybrid','slope_hybrid','gru','ehr','no_online']})
  log(site,seed,'guard')
 res={k:arr(v) for k,v in avg(preds).items()}
 if site=='eicu':
  np.savez_compressed(P/'external_matched.npz',**res,index=ii)
 else:
  v=np.load(I.A/'events.npz')['y'][ii,3:]
  mask=np.isfinite(v)
  score={k:T(np.nanmean(abs(v-q),1)[:,None]*15) for k,q in res.items()}
  rows,_=stats('a',site,pid,score,T(np.zeros((len(v),1))))
  save('C_mimic',[{k:r[k] for k in r if k not in ['sign','magnitude','opposite','abs_pred','abs_truth']} for r in rows])
scale=scales['rw']
for site in ['mimic','eicu']:guard(site)
log('C COMPLETE')
