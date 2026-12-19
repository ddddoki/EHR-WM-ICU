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

def selrisk(lossval,s,ix,c,boot):
 order=s.argsort(stable=True)
 patient=t.as_tensor(ix,device='cuda')[order]
 vals=lossval.double()[order]
 n=T(c).double()[patient]
 out=[]
 # Select half of the patient weight, recomputing the rank on each draw.
 for cnt in boot.split(384):
  mass=cnt[:,patient]/n
  keep=mass.minimum((cnt.sum(1,True)*.5-(mass.cumsum(1)-mass)).clamp_min(0))
  out.append((keep@vals)/keep.sum(1))
 return t.cat(out)
src=panel();ii,X,x,ll,a,pid,tick=src
nets=[(cuda(I.load(s)),backbone(s)) for s in I.m.SEEDS]
pat,ix,c=np.unique(pid,return_inverse=True,return_counts=True)
boots=np.random.default_rng(9821).multinomial(len(c),np.full(len(c),1/len(c)),size=5000)
boot=T(np.vstack([np.ones(len(c)),boots])).double()
rows=[]
for regime in ['stable','independent','drift','ood','clean']:
 X,x,u,tick,prefix,b,h,rate=synth(src,regime,661931)
 ab,w,dis=analytic(h,rate,u,tick,prefix)
 ll,_=replay(h,rate)
 vv=[]
 for model,enc in nets:
  raw=forward(model,X,x,encode(enc,X),ll,u)
  tmp=[I.update(model,x,a0,dict(map60=prefix,chart60=tick),v) for a0,v in zip(u.unbind(1),raw[1])]
  paths=t.stack([q[2] for q in tmp],1)*15
  d=paths[:,[0,0,1]]-paths[:,[1,2,2]]
  post=tmp[0][1][:,None,:,None]
  rw=(post*d).sum(2)
  vv.append(dict(var=((d-rw[:,:,None]).square()*post).sum(2).mean((1,2)),rw=rw.flatten(1)))
 rw=avg(vv)
 for name,v,score in [('rw',rw['rw'],rw['var']),('bank',ab['bank'],dis)]:
  z=loss(v,b)
  risks={l:selrisk(z,q,ix,c,boot) for l,q in [('dose',a[:,1,0]),('history_sd',h.std(1)),('predicted_size',v.abs().mean(1)),('disagreement',score)]}
  for rule,risk in risks.items():
   savev=arr(risk-risks['disagreement'])
   lo,hi=np.quantile(savev[1:],[.025,.975])
   rows.append(dict(regime=regime,predictor=name,rule=rule,mae=float(risk[0]),mae_full=float((weights(pid)*z).sum()),save_disagreement=savev[0],lo=lo,hi=hi))
 log('risk',regime,'done')
save('B_select',rows)
log('RANK COMPLETE')
