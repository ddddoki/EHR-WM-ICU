"""New simulator draws. Reuse the fixed fitted bank and the previous analytical baselines."""
from history_sim import *
sys.path.insert(0,str(old.parent))
from evaluate import analytic
@t.inference_mode()
def main(seed):
    src=panel()
    for reg in ['stable','independent','drift','ood']:
        X,x,u,tick,prefix,b,h,rate=synth(src,reg,seed)
        d=fit(x,u,tick,prefix)
        baseline,_,_=analytic(h,rate,u,tick,prefix)
        y={k:pair(d[k]) for k in ['single','dual','four','lin','lin45']}
        for k in ('k2','bank','k13','no_history_fit'):y[k]=baseline[k]
        v={k:bypt(src[5],abs(arr(p-b))) for k,p in y.items()}
        np.savez(J/'private'/f'rep_{seed}_{reg}.npz',**v)
        print(reg,seed,'completed',flush=True)
if __name__=='__main__':main(int(sys.argv[1]))
