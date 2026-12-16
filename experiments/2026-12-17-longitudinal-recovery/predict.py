"""Score one occasion from its three features and previously closed episodes."""
from pathlib import Path
import json,numpy as np
from scipy.special import expit
from memory import thin,memory

def predict(anchor_features,history,mode='longitudinal',folder=Path(__file__).resolve().parent):
    """History rows: onset gap hours, baseline MAP, old/new dose x10, early/late mean MAP,
    early/late counts, subsequent change, re-escalation, other pressor at prior onset.
    Use only available measurements, as constructed by past.episodes. No identifiers.
    """
    coef=json.loads((folder/'weights.json').read_text())
    half=json.loads((folder/'selection.json').read_text())['choice']['half']
    if mode not in ('longitudinal','recent','static','context','last','stable'):raise ValueError(mode)
    a=np.asarray(anchor_features,float)
    if a.shape!=(3,) or not np.isfinite(a).all():raise ValueError('Invalid features')
    base=float(np.r_[a,1]@coef['anchor'])
    if not len(history):return float(expit(base))
    h=np.asarray(history,float)
    if h.ndim!=2 or h.shape[1]!=11 or not np.isfinite(h).all():raise ValueError('Invalid history')
    h=h[h[:,0]>4.25+1.e-6]
    if not len(h):return float(expit(base))
    if np.any(h[:,2]<=h[:,3]) or np.any(h[:,3]<0) or np.any(h[:,6:8]<1):raise ValueError('Invalid historical action or measurement')
    r=thin(np.c_[np.zeros(len(h)),h])
    ref=(np.array(coef['early']),np.array(coef['rebound']))
    m=memory(r,1,ref,half,mode)
    return float(expit(base+m[0]@coef[mode]))
