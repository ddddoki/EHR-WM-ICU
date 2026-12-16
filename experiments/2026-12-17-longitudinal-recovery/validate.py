from predict import predict
from fit import dataset,root
import numpy as np
from past import episodes
# Late-entered MAP and ongoing episodes cannot influence the forecast.
rows=[('map',.9,.95,80,1),('map',2,2,70,1),('map',4,4.3,79,1)]
timeline=np.array([0.,1.]);rates=np.array([[0,0,0],[1.,0,0],[.5,0,0]])
assert episodes(timeline,rates,rows,6)==episodes(timeline,rates,rows+[('map',4.5,5.26,15,2)],6)
ev=dataset('reserved');r=ev['rows'];pr=np.load(root/'predictions.npz')
for k in range(len(ev['p'])):
    a=ev['x'][k,:3];h=r[r[:,0]==k,1:]
    z=predict(a,h)
    if k%25==0:
        fake=np.array([[4.25,80,1,.5,75,85,1,2,0,0,0]])
        assert predict(a,np.vstack([fake,h[::-1]]))==z
    assert abs(z-pr['longitudinal'][k])<1.e-10
print('validated',len(ev['p']))
