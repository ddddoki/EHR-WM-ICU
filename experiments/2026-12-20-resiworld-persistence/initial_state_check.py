"""Deterministic check of the initial-state extension. No patient data or training.
Run with Python 3 and NumPy. All values are normalized deviations, times in minutes.
"""
from pathlib import Path
import csv
import numpy as np

OUT = Path(__file__).with_name('initial_state_results.csv')
N = 64
PRE = np.random.default_rng(1907).uniform(-0.9, 0.9, (12, N))
PRE[-1] = 0.0
# Three illustrative input deviations from the reference (not clinical doses).
U = np.array([[0.0]*8, [-0.25, -0.5, -0.75]+[-1.0]*5, [-1.0]*8]).T
# 2 assignments x 3 feedback regimes x 2 timescale pairs x history x scenario x plan
R = np.array([[10.,15.],[45.,90.]])[:,None,:,None,None,None]
T = R[::-1]
K = np.array([0., 4., 4.])[None,:,None,None,None,None]
TC = np.where(np.arange(3)[None,:,None,None,None,None] == 1, R, 90.)
REGIME = ['linear','feedback_cancelled_Tc_eq_rho','feedback_fixed_Tc_90']
STATE = ['equilibrium','shared_prehistory','same_full_state','matched_y_and_slope']
# g = 1. Treatment, MAP and compensation are measured in consistent normalized units.
def rhs(x, u):
    d, y, c = x
    return np.array([(u-d)/R, (d+c-y)/T, (K*np.maximum(-y,0)-c)/TC])

def advance(x, u, step, minutes):
    for _ in range(round(minutes/step)):
        a = rhs(x, u)
        b = rhs(x+step*a/2, u)
        c = rhs(x+step*b/2, u)
        e = rhs(x+step*c, u)
        x = x + (step/6)*(a+2*b+2*c+e)
    return x

def run(step):
    x = np.zeros((3,2,3,2,N,1,1))
    for u in PRE:
        x = advance(x, u[:,None,None], step, 30)
    x = np.tile(x,(1,1,1,1,1,4,3))
    x[...,0,:] = 0.
    # Set the swapped model's initial state identical to the first assignment.
    x[:,1,...,2:,:] = x[:,0,...,2:,:]
    # In scenario 4 change only hidden d in that swapped model to match y'(0).
    d,y,c = x[:,0,...,3,:]
    x[0,1,...,3,:] = y-c + (R[0,...,0,:]/T[0,...,0,:])*(d+c-y)
    paths = [x[1]]
    for u in U:
        for _ in range(6):
            x = advance(x,u,step,5)
            paths.append(x[1])
    # axes now time, feedback, pair, history, initial state, plan
    gap = np.stack(paths)[:,0] - np.stack(paths)[:,1]
    max_abs = np.max(np.abs(gap),axis=(0,3,5))
    # max |(A_u - A_v) - (B_u - B_v)| over all three plan pairs
    max_contrast = np.max(np.ptp(gap,axis=-1),axis=(0,3))
    assert max_contrast[0].max() < 1e-10
    assert max_abs[:2,:,[0,1,3]].max() < 1e-10
    assert max_abs[0,:,2].min() > 1e-2
    assert max_contrast[1,:,2].min() > 1e-3
    assert max_contrast[2,:,0].min() > 1e-3
    return np.stack([max_abs, max_contrast])

if __name__ == '__main__':
    coarse, fine = run(0.5), run(0.25)
    print('Largest change after halving step', np.max(abs(fine-coarse)))
    with OUT.open('w', encoding='utf-8', newline='') as file:
        w = csv.writer(file)
        w.writerow(['regime','rho_tau_min','initialization','max_y_gap','max_contrast_gap','step_check_max_change'])
        for i,regime in enumerate(REGIME):
            for j,pair in enumerate(['10_45','15_90']):
                for m,initial in enumerate(STATE):
                    v = fine[:,i,j,m]
                    w.writerow([regime,pair,initial,*v,np.max(abs(v-coarse[:,i,j,m]))])
            print(regime, '\n', np.max(fine[:,i],axis=1).T)
