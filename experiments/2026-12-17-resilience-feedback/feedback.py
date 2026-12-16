"""Small residual feedback adapter. All inputs available at origin."""
import torch as t
from torch import nn
class Feedback(nn.Module):
    def __init__(self,n,active):
        super().__init__()
        self.net=nn.Sequential(nn.Linear(n,32),nn.SiLU(),nn.Linear(32,5))
        nn.init.zeros_(self.net[-1].weight);nn.init.zeros_(self.net[-1].bias)
        self.active=active
    def forward(self,h,p,ref):
        b,r,l,k,a=self.net(h).unbind(1)
        gain=.6*t.tanh(r)
        base=p+.25*t.tanh(b[:,None])+gain[:,None]*(p-ref[:,None])
        # Delta from the base trajectory, and compensation state.
        tau=15+105*l.sigmoid();T=30+150*a.sigmoid()
        strength=4*(k-2.5).sigmoid() if self.active else k*0
        ex=(-15/tau).exp();ec=(-15/T).exp()
        dx=t.zeros_like(b);c=t.zeros_like(b);out=[]
        prev=ref
        for new in base.unbind(1):
            for q in ((new+prev)*.5,new):
                c=ec*c+(1-ec)*strength*(ref-q-dx).relu()
                dx=ex*dx+(1-ex)*c
            prev=new
            out.append(new+dx)
        return t.stack(out,1)
