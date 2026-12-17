"""Clock-aware latent state at the index time. No delayed record can be fed to forward()."""
import torch as t
from torch import nn
import torch.nn.functional as F
import numpy as np
ARMS=('Off','Gate','State','Full')
STEPS=(5,10,20,40,80)
class Clock(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder=nn.Sequential(nn.Linear(64,64),nn.SiLU(),nn.Linear(64,32),nn.SiLU())
        self.state=nn.Linear(32,3)
        self.dynamics=nn.Linear(32,4)
        self.gain=nn.Sequential(nn.Linear(4,12),nn.Tanh(),nn.Linear(12,4))
        for layer in (self.state,self.dynamics,self.gain[-1]):
            nn.init.zeros_(layer.weight);nn.init.zeros_(layer.bias)
        with t.no_grad():self.state.bias[0]=-.7
        h=t.arange(1,9)*30.
        self.register_buffer('time',h)
        tau=60.
        self.register_buffer('kernels',t.stack([1-t.exp(-h/tau) if r==0 else
            1-(tau*t.exp(-h/tau)-r*t.exp(-h/r))/(tau-r) for r in (0.,10.,45.,90.)]))
    def forward(self,x,du,base,hold,arm):
        h=self.encoder(x)
        gate,shift,sd=self.state(h).unbind(1)
        prob=gate.sigmoid()
        loc=2.5*t.tanh(shift/2.5)
        sigma=.15+F.softplus(sd)
        correction=prob*loc
        uncertainty=(prob*sigma.square()+prob*(1-prob)*loc.square()+1e-6).sqrt()
        z=self.dynamics(h)
        tau=15+150*z[:,0:1].sigmoid()
        decay=t.exp(-self.time/tau)
        # The same posterior state is propagated in both scenarios.
        drift=10*correction[:,None]*decay + 3*z[:,1:2].tanh()*decay+3*z[:,2:3].tanh()*(1-decay)
        gain=self.gain(t.stack([correction,prob,uncertainty,z[:,3]],1))
        inc=du[:,None].clamp(-3,3)*(gain.tanh()@self.kernels)/4
        if arm=='State':inc=inc*0
        return base+drift+inc,hold+drift,gate,loc,sigma
def objective(outputs,targets,arm):
    mu,_,gate,loc,sigma=outputs
    y,w,ow,aux=targets
    flag,offset,wt=aux.unbind(1)
    def avg(v,w):return (v*w).sum()/w.sum()
    err=F.smooth_l1_loss(mu,y,reduction='none',beta=4.)
    task=.5*(avg(err,w)+avg(err,ow))
    if arm=='Off':return task
    gate_loss=avg(F.binary_cross_entropy_with_logits(gate,flag,reduction='none'),wt)
    if arm=='Gate':return task+gate_loss
    z=(offset/10-loc)/sigma
    nll=avg(sigma.log()+.5*z.square(),wt*flag)
    return task+gate_loss+nll
