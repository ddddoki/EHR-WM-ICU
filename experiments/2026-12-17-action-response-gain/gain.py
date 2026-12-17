"""Dose-increment adapter with historical sensitivity and action-response difference supervision."""
import torch as t
from torch import nn
import torch.nn.functional as F
import numpy as np
EPOCHS=(5,10,20,40,80)
ARMS=('Shared','Difference','Personal','Joint')
def kernels():
    age=t.arange(1,9)*30.
    out=[]
    for tau in (30.,90.):
        for rho in (0.,10.,45.,90.):
            if rho==0:k=1-t.exp(-age/tau)
            elif rho==tau:k=1-(1+age/tau)*t.exp(-age/tau)
            else:k=1-(tau*t.exp(-age/tau)-rho*t.exp(-age/rho))/(tau-rho)
            out.append(k)
    return t.stack(out)
def net(d):
    a=nn.Sequential(nn.Linear(d,32),nn.SiLU(),nn.Linear(32,8))
    nn.init.zeros_(a[-1].weight);nn.init.zeros_(a[-1].bias)
    return a
class Gain(nn.Module):
    def __init__(self):
        super().__init__()
        self.shared=net(18)
        self.personal=net(16)
        self.register_buffer('kernel',kernels())
    def forward(self,x,e,g,du,base,personal):
        a=self.shared(x)
        b=g[:,None]*self.personal(e) if personal else t.zeros_like(a)
        # Signed corrections; no reward for inflating schedule separation.
        q=4*t.tanh(a+b)
        correction=du.clamp(-3,3)[:,None]*(q@self.kernel)/8
        return base+correction,.005*(a.square().mean()+b.square().mean())
def objective(mu,y,b,ow,w,idx,rank):
    def huber(z):return F.smooth_l1_loss(z,t.zeros_like(z),beta=4.,reduction='none')
    def weighted(x,v):return (x*v).sum()/v.sum()
    err=huber(mu-y)
    loss=.5*weighted(err,ow)+.5*weighted(err,w)
    if rank:
        i,j,k=idx[:,0],idx[:,1],idx[:,2]
        pred=(mu[i,k]-b[i])-(mu[j,k]-b[j])
        actual=(y[i,k]-b[i])-(y[j,k]-b[j])
        loss=loss+.5*huber(pred-actual).mean()
    return loss
