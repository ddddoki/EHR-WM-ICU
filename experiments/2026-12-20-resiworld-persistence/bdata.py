from core import *
# All models see the same 48 simulated half-hour MAP readings, including the index.
# History is a controlled reconstruction on real dosing traces, not actual chart MAP.
def params(rng,n,ood=False):
 r,tau=np.array([[10,45],[45,10],[90,15],[15,90]])[rng.integers(4,size=n)].T
 gain=rng.choice([.65,.85,1.15,1.35],n)*rng.choice([1.,1.,.5,2.],n)
 k=rng.choice([0.,0.,3.4,4.6],n)
 tc=rng.choice([76.5,103.5],n)
 if ood:
  r=rng.uniform(6,115,n);tau=rng.uniform(9,140,n);gain*=1.2
 return t.as_tensor(np.column_stack([r,tau,gain,k,tc]),device='cuda',dtype=t.float64)
def synth(src,regime,seed):
 ii,X,x,ll,a,pid,tick=src
 n=len(ii); u=truth.plans(a)
 rng=np.random.default_rng(seed)
 future=params(rng,n);past=params(rng,n);ood=params(rng,n,True)
 noise=T(rng.normal(size=(n,50)))
 if regime=='ood':future=ood
 if regime in ('stable','ood','clean'):past=future
 # Pad the first recorded rate one grid interval into the past.
 rate=x[:,:,1].clamp(0,15).double().log1p()
 ref=rate[:,[0]]
 act=t.cat([rate[:,[0]],rate[:,:-1]],1)
 steps=(act-ref)*5.207179
 forward=(u[:,:,:,0].double().clamp(0,15).log1p()-ref[:,None])*5.207179
 d=y=c=t.zeros_like(ref)
 hist=[];late=[];obs=t.zeros_like(tick.double());tt=tick.double().nan_to_num()
 def rhs(d,y,c):
  return (dose-d)/r,(g*d-y+c)/tau,(k*(-y).relu()-c)/tc
 for j in range(56):
  if j<48:
   z=past
   if regime=='drift':z=past+(future-past)*(j/48)
   dose=steps[:,j:j+1]
  else:
   z=future;dose=forward[:,:1 if j<50 else 3,j-48]
  r,tau,g,k,tc=z.split(1,1)
  # RK4 at 2-min steps before index, 1 minute after.
  dt=2 if j<48 else 1
  for m in range(0,30,dt):
   before=y
   a1,b1,c1=rhs(d,y,c)
   a2,b2,c2=rhs(d+a1*dt/2,y+b1*dt/2,c+c1*dt/2)
   a3,b3,c3=rhs(d+a2*dt/2,y+b2*dt/2,c+c2*dt/2)
   a4,b4,c4=rhs(d+a3*dt,y+b3*dt,c+c3*dt)
   d=d+dt/6*(a1+2*a2+2*a3+a4);y=y+dt/6*(b1+2*b2+2*b3+b4);c=c+dt/6*(c1+2*c2+2*c3+c4)
   if j in [48,49]:
    frac=tt-((j-48)*30+m)
    obs=t.where((frac>0)&(frac<=1),before+frac*(y-before),obs)
  if j<48:hist.append(y)
  if j>=51:late.append(y)
 sd=I.m.noise_scale(x)*15*(.25 if regime=='clean' else 1)
 h=t.cat(hist,1).float()+sd*noise[:,:48]
 prefix=((obs.float()+sd*noise[:,48:])/15).masked_fill(~tick.isfinite(),t.nan)
 target=t.stack(late,2).float()
 assert target.shape==(n,3,5) and target.isfinite().all()
 # Same scheduled monitoring process for every policy. Recompute all MAP features.
 xx=T(X.copy());xx[:,:,1]=h/15;xx[:,:,17]=1;xx[:,:,18]=0
 xx[:,:,19]=np.log(2);xx[:,:,20]=0
 for j in range(48):
  k0=max(0,j-4)
  xx[:,j,3]=(h[:,j]-h[:,k0:j+1].mean(1))/15
  xx[:,j,5]=(h[:,j]-h[:,k0])/15/max(.5,(j-k0)*.5)
 sub=xx[:,:,[1,9,10,11,12,17,18,19,33]]
 assert sub.isfinite().all()
 return arr(xx),sub,u,tick,prefix,pair(target),h,rate
def encode(net,X):
 out=[]
 for i in range(0,len(X),512):
  h=net.states(T(X[i:i+512]))[:,[-5,-1]]
  out.append(net.head(h))
 return t.cat(out)
def backbone(seed):
 sys.path.insert(0,str(R/'csd_full_revision_20261205'))
 import net
 m=net.Paths()
 m.load_state_dict(I.state(R/'csd_full_revision_20261205'/f'f3_s{seed}'/'path.pt'))
 return m.m1.eval().cuda()
def replay(h,rate):
 # On the common half-hour grid, score the first MAP after a dose change.
 # Retain the 4 largest recency-adjusted perturbations over the last 12 hours.
 delta=t.diff(rate,dim=1)[:,-25:-1].float();dy=t.diff(h,dim=1)[:,-24:]
 w=(-T(range(24,0,-1))/24).exp()
 idx=(delta.abs()*w.square()).topk(4,dim=1).indices
 d=delta.gather(1,idx)
 v=dy.gather(1,idx)
 sig=(dy.std(1,keepdim=True)/1.4142).clamp(1.,22.)
 def score(val):
  f=d[:,:,None]*5.207179*filterkernel(T(30.)).float()
  e=(val[:,:,None]-f)/sig[:,:,None]
  l=-2.5*t.log1p(e.square()/2)
  return ((l-l.mean(-1,keepdim=True))*w[idx][:,:,None]).sum(1).clamp(-4,4)
 return score(v),score(v.roll(1,1))
