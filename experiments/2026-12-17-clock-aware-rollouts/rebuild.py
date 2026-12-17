"""Repeat the chart audit on all origins. Do not select on follow-up for the auxiliary target."""
from pathlib import Path
H=Path(__file__).resolve().parent
f=H.parent/'resiworld_limit_20261217'/'reconstruct.py'
code=f.read_text(encoding='utf8')
code=code[:code.index('    sel=np.load(')]+"""    ix=np.arange(len(t));lookup=ix
"""+code[code.index('    out=np.full'):]
code=code.replace('old=np.flatnonzero(entered[:right]<tm)[-1]','''available=np.flatnonzero(entered[:right]<tm)
                if not len(available):continue
                old=available[-1]''').replace('    assert np.isfinite(out).all()','    print("visible",np.isfinite(out[:,0]).sum(),len(out))').replace("rows=sel['rows']","rows=ix")
exec(code)
