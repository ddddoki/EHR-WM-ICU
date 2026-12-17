"""Independent subject-specific random slopes on residual dose, deterministic paired draws."""
from pathlib import Path
s=Path('repeat.py').read_text().split('q={}')[0]
exec(s)
out={}
for gain in [1,2,4,8,16]:
    samples=[]
    for seed in [1203,1204,1205]:
        r=trial(True,gain,seed)
        samples.append(r['values']['slope_gain'])
    out[str(gain)]=samples
    print(gain,np.round(samples,4),flush=True)
save('random_gain',out)
