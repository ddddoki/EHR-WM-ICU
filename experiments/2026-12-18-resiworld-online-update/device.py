"""Claim only an idle GPU at model boundaries. Otherwise use the two allocated CPUs."""
import subprocess,os,time
def choose():
    if os.environ.get('ONLINE_CPU_ONLY'):return 'cpu'
    try:
        import torch
        def query(k):return subprocess.check_output(['nvidia-smi',k,'--format=csv,noheader,nounits'],text=True,timeout=8)
        def idle():
            busy=query('--query-compute-apps=gpu_uuid')
            return {int(i) for i,u,m,v in (x.split(',') for x in query('--query-gpu=index,uuid,memory.used,utilization.gpu').splitlines()) if int(m)<20 and int(v)==0 and u.strip() not in busy}
        if os.environ.get('ONLINE_ALLOCATED_GPU'):return os.environ['ONLINE_ALLOCATED_GPU']
        ids=idle()
        if ids:
            time.sleep(1)
            ready=ids&idle()
            if ready:
                dev='cuda:'+str(min(ready));torch.cuda.set_device(dev)
                os.environ['ONLINE_ALLOCATED_GPU']=dev
                print('using',dev,flush=True);return dev
    except Exception as e:
        print('no GPU selected',type(e).__name__,flush=True)
    return 'cpu'
