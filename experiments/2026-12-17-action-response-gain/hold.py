"""Replay the same held pre-change schedule with archived baseline networks."""
from pathlib import Path
H=Path(__file__).resolve().parent
s=(H.parent/'resiworld_compensation_20261217'/'prepare_eval.py').read_text()
s=s.replace("dev='cuda' if torch.cuda.is_available() else 'cpu'","dev='cpu'").replace("action[:,:,0]=a['info'][:,1:2]","assert np.isfinite(action).all()").replace("H/'panel.npz'","H/'hold.npz'")
exec(s)
