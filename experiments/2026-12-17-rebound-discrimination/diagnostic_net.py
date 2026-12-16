"""Signed adjustment with competing response trajectories and a first-observation hazard."""
import torch as t
from torch import nn
import torch.nn.functional as F
MODES=('Init','NoForce','NoAux','NoDynamics')
class Rebound(nn.Module):
    def __init__(self,n,mode):
        super().__init__()
        self.mode=mode
        self.two=True
        self.timed=mode!='NoAux'
        self.net=nn.Sequential(nn.Linear(n,64),nn.LayerNorm(64),nn.SiLU(),nn.Dropout(.2),
                               nn.Linear(64,32),nn.SiLU(),nn.Dropout(.1))
        self.head=nn.Linear(32,11)
        nn.init.normal_(self.head.weight,0,.025);nn.init.zeros_(self.head.bias)
        self.hazard=nn.Linear(32,5)
        self.offset=nn.Parameter(t.zeros(()))
        self.scale=nn.Parameter(t.zeros(()))
        self.register_buffer('clock',t.tensor([45.,75.,105.,135.,165.]))
    def forward(self,x,ref,start,prior):
        h=self.net(x)
        q=self.head(h)
        # Coordinates relative to the half-return threshold in 10 mmHg units.
        time=self.clock
        tau=12+156*q[:,1:2].sigmoid()
        tc=12+156*q[:,2:3].sigmoid()
        up,down=F.softplus(q[:,3:5]).unbind(1)
        force=(up-down)[:,None]*(-start[:,None]).clamp(0,3)
        # Two serial exponential relaxations; the signed force can stabilize or depress pressure.
        carry=(-time/tau).exp()
        sat=1-(-time/tc).exp()
        if self.mode=='NoForce':force=force*0
        center=ref+(start[:,None]-ref[:,:1])*carry+force*sat+.5*q[:,5:6].tanh()
        if self.mode=='NoDynamics':center=ref
        gap=F.softplus(q[:,6:7]+q[:,7:8]*(time-105)/120)
        # Order the two conditional means but allow individual time points to cross the threshold.
        shape=center-center.mean(1,keepdim=True)
        mean=center.mean(1,keepdim=True)
        pos=shape+F.softplus(mean+q[:,8:9])+.3*gap
        neg=shape-F.softplus(-mean+q[:,9:10])-.3*gap
        if self.two:
            margin=pos.mean(1)+neg.mean(1)
        else:
            margin=center.mean(1)
        prior_logit=prior*(1+.4*self.scale.tanh())+self.offset
        if self.mode=='Standalone':prior_logit=self.offset
        logit=prior_logit+q[:,0]
        if self.mode!='Direct':logit=logit+.5*margin.tanh()
        p=logit.sigmoid()
        traj=p[:,None]*pos+(1-p[:,None])*neg if self.two else center
        hazard=self.hazard(h)+traj*(.5+q[:,10:11].sigmoid())
        return logit,traj,neg,pos,hazard
    def objective(self,out,label,obs,target,wt):
        logit,traj,neg,pos,hazard=out
        loss=F.binary_cross_entropy_with_logits(logit,label,reduction='none')
        if self.mode!='NoAux':
            z=t.where(label[:,None].bool(),pos,neg) if self.two else traj
            e=F.smooth_l1_loss(z,target,beta=.5,reduction='none')
            loss=loss+.25*(e*obs).sum(1)/obs.sum(1).clamp_min(1)
        if self.timed:
            hit=(target>=0).float()*obs
            risk=obs*((hit.cumsum(1)-hit)==0)
            ll=F.binary_cross_entropy_with_logits(hazard,hit,reduction='none')
            loss=loss+.20*(ll*risk).sum(1)/risk.sum(1).clamp_min(1)
        return (loss*wt).mean()
