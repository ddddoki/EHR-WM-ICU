"""Nine deterministic histories for a controlled test of timing changes.
No patient data. Run in the supplement directory. The fitter is the clinical
project's analytical comparator, not the final neural contrast readout.
"""
from pathlib import Path
import sys
import math
import numpy as np
import torch as t
import csv
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from dynamics import fit,SCALE
t.set_num_threads(1)
SCALES=(10,45,90)
TAU=60.
def response(a,r):
    return 1-(r*np.exp(-a/r)-TAU*np.exp(-a/TAU))/(r-TAU)
def step(state,r,input):
    x,y=state
    dr=np.exp(-30/r)
    dy=np.exp(-30/TAU)
    return input+(x-input)*dr,input+(y-input)*dy+(x-input)*r*(dr-dy)/(r-TAU)
def dataset():
    # The dose at bin j acts on the subsequent interval. On both plans it is
    # 0.5 during the first hour. The input is log(1+dose) relative to time 0.
    d=np.where(np.arange(48)//4%2==0,0.1,0.8)
    tr=lambda q:SCALE*(math.log1p(q)-math.log1p(d[0]))
    u=t.zeros(9,2,8,2)
    u[:,:,0:2,0]=0.5
    u[:,0,2:,0]=0.5
    x=t.zeros(9,48,9)
    x[:,:,1]=t.tensor(d)
    x[:,:,5]=x[:,:,7]=1
    time=t.tensor([[30.,60.]]*9)
    obs=t.zeros(9,2)
    pairs=[(a,b) for a in SCALES for b in SCALES]
    rows=[]
    for i,(past,future) in enumerate(pairs):
        st=(0.,0.)
        for j in range(48):
            x[i,j,0]=st[1]/15
            if j<47:st=step(st,past,tr(d[j]))
        for j in range(2):
            st=step(st,future,tr(0.5))
            obs[i,j]=st[1]/15
        hold=stop=st
        for j in range(6):
            hold=step(hold,future,tr(.5))
            stop=step(stop,future,tr(0))
            assert abs(hold[1]-stop[1]-SCALE*math.log1p(.5)*response((j+1)*30,future))<1e-9
    with t.no_grad():
        model=fit(x,u,time,obs)
    for i,(past,future) in enumerate(pairs):
        for j in range(5):
            truth=SCALE*math.log1p(.5)*response((j+2)*30,future)
            row=dict(past_min=past,future_min=future,horizon_h=2+j*.5,truth=truth)
            for name in ('single','dual','four'):
                row[name]=float(model[name][i,0,j]-model[name][i,1,j])
            rows.append(row)
    return rows
def mae(rows,name):
    return np.array([abs(z[name]-z['truth']) for z in rows]).reshape(3,3,5).mean(2)


if __name__=='__main__':
    rows=dataset()
    with (HERE/'timescale_examples.csv').open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n')
        w.writeheader()
        w.writerows(rows)
