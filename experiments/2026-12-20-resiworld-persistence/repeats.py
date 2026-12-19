from bdata import *
testgpu()
def analytic(h,rate,u,tick,prefix,common=False):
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
 if common:sigma=t.full_like(sigma,6.841812)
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

# Additional stress test. Freeze the previously selected scales, never select on these draws.
src=panel()
pid=src[5]
assert json.loads((O/'B_choice.json').read_text())['dual']=='10+90'
rows=[]; all_score={}
_,ix,n=np.unique(pid,return_inverse=True,return_counts=True)
def score(v,b):
 return np.bincount(ix,weights=arr(loss(v,b)))/n
for seed in (775081,775082,775083):
 for setting in ('stable','independent','drift','ood','clean'):
  _,x,u,tick,prefix,b,h,rate=synth(src,setting,seed)
  for common in (False,True):
   q,_,_=analytic(h,rate,u,tick,prefix,common)
   out={k:score(q[k],b) for k in ['bank','k2','k13','no_history_fit','equal_fit','history_only']}
   for key,m in out.items():
    all_score.setdefault((setting,int(common),key),[]).append(m)
    rows.append(dict(seed=seed,setting=setting,common_noise=int(common),method=key,mae=m.mean()))
  log(seed,setting,'ok')
save('B_repeats',rows)
n=len(n)
w=np.random.default_rng(9821).multinomial(n,np.full(n,1./n),size=5000)/n
est={k:np.mean(v,0) for k,v in all_score.items()}
results=[]
for common in (0,1):
 for base in ('no_history_fit','k2','k13','equal_fit','history_only'):
  diffs={}
  for s in ['stable','independent','drift','ood','clean']:
   diffs[s]=est[s,common,base]-est[s,common,'bank']
  diffs['interaction']=diffs['stable']-diffs['independent']
  for s,d in diffs.items():
   lo,hi=np.quantile(w@d,[.025,.975])
   results.append(dict(common_noise=common,baseline=base,setting=s,benefit=d.mean(),lo=lo,hi=hi))
save('B_recheck',results)
log('REPEATS COMPLETE')
