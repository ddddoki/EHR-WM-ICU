"""Run the identical programs on two allowed logical CPUs. No edits to archived sources."""
import os,sys,types
from pathlib import Path
H=Path(__file__).resolve().parent
os.sched_setaffinity(0,sorted(os.sched_getaffinity(0))[:2])
os.environ.update(CUDA_VISIBLE_DEVICES='',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='2',MKL_NUM_THREADS='2')
task=sys.argv.pop(1)
assert task in ('clinical','evaluate')
for name in ['core','bdata','clinical','evaluate']:
 p=H.parent/'resiworld_review_ab_20261220'/(name+'.py') if name in ('core','bdata') else H/(name+'.py')
 s=p.read_text().replace("'cuda'","'cpu'").replace('.cuda()', '.cpu()').replace('t.cuda.get_device_name(0)',"'CPU x2'")
 if name==task:
    exec(compile(s,str(p),'exec'),{'__file__':str(p),'__name__':'__main__'})
    break
 m=types.ModuleType(name);m.__file__=str(p);sys.modules[name]=m
 exec(compile(s,str(p),'exec'),m.__dict__)
