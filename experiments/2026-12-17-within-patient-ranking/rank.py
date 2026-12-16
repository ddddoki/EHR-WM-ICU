"""Learn one time-varying resilience score per origin using a within-person pair loss."""
import torch as t
from torch import nn
import torch.nn.functional as F
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
LAM=(0.,.1,.3,1.)
EPOCHS=(1,3,6,10,15,25,40)
def logistic(x,y,w,i,j,pw,lam):
    x=np.c_[x,np.ones(len(x))].astype('d')
    a=x[i]-x[j]
    def fn(b):
        v=x@b;z=a@b
        ce=np.average(np.logaddexp(0,v)-v*y,weights=w)
        g=x.T@(w*(expit(v)-y))/w.sum()
        rank=np.average(np.logaddexp(0,-z),weights=pw)
        g-=lam*(a.T@(pw*expit(-z)))/pw.sum()
        return ce+lam*rank,g
    res=minimize(fn,np.zeros(x.shape[1]),jac=True,tol=1e-8)
    assert np.max(np.abs(res.jac))<1e-5
    return res.x
class DynamicScore(nn.Module):
    def __init__(self,n):
        super().__init__()
        self.state=nn.Sequential(nn.Linear(n,32),nn.SiLU(),nn.Dropout(.15),nn.Linear(32,16),nn.SiLU())
        self.modes=nn.Linear(16,6)
        nn.init.zeros_(self.modes.weight);nn.init.zeros_(self.modes.bias)
        self.register_buffer('t',t.tensor([45.,75.,105.,135.,165.]))
    def forward(self,x,innovation,margin,anchor):
        q=self.modes(self.state(x))
        decay=t.exp(-self.t/(15+150*q[:,0:1].sigmoid()))
        # Condition on the observed early departure, within-window trend and latest pressure.
        innovation=innovation.clamp(-3,3)
        retained=(innovation*q[:,1:4].tanh()).sum(1,keepdim=True)
        delayed=q[:,4:5].tanh()*(-margin).clamp(0,3)
        score=anchor+q[:,5]+(retained*decay+delayed*(1-decay)).mean(1)
        return score
def objective(logits,labels,event_weight,pos,neg,pair_weight,lam):
    event=(event_weight*F.binary_cross_entropy_with_logits(logits,labels,reduction='none')).sum()/event_weight.sum()
    order=(F.softplus(logits[neg]-logits[pos])*pair_weight).sum()/pair_weight.sum()
    return event+lam*order
