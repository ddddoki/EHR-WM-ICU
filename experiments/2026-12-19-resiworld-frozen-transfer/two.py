import os, sys, time
def stats():
    with open('/proc/stat') as f:
        return {int(a[0][3:]):[sum(map(int,a[1:9])),int(a[4])] for line in f if (a:=line.split()) and a[0].startswith('cpu') and a[0][3:].isdigit()}
a=stats()
time.sleep(.4)
b=stats()
def cost(i):return 1-(b[i][1]-a[i][1])/max(1,b[i][0]-a[i][0])
cores=sorted(os.sched_getaffinity(0),key=cost)[:2]
os.sched_setaffinity(0,set(cores))
print("CPU affinity",cores,flush=True)
os.execv(sys.executable,[sys.executable,"-Bu",*sys.argv[1:]])
