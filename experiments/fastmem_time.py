"""Seconds per policy update on one core, tracking kernels, H=100. usage: fastmem_time.py code_folder out.json"""
import subprocess,sys,json,os,tempfile
C=os.path.abspath(sys.argv[1]); o={}
def go(D,code):
    d=tempfile.mkdtemp(); s=open(C+'/tracking.py').read(); a='G,R,A,D,H,RHO=4,4,2,10,20,.2'; assert a in s
    open(d+'/tracking.py','w').write(s.replace(a,f'G,R,A,D,H,RHO=4,4,2,{D},100,.2')); open(d+'/fastmem.py','w').write(open(C+'/fastmem.py').read()); return float(subprocess.run([sys.executable,'-c',code],cwd=d,capture_output=True,text=True,check=True).stdout.split()[-1])
pre="""
import time,numpy as np; from tracking import *
P=env(.05,200); N=np.full((G,E,A),1e6); be=np.full((G,E,A),.01)
def best(f):
    f(); v=[]
    for _ in range(3): t=time.perf_counter(); f(); v.append(time.perf_counter()-t)
    print(min(v))
"""
for D in (4,6,8,10,12):
    o[f'mvp{D}']=go(D,pre+"best(lambda:plan(P,N,1,KB0,LD,TT))"); o[f'ada{D}']=go(D,pre+"best(lambda:plan(P,N,2,cert(P,be,True),LD,TT))")
f=pre+"import fastmem as F\nD=%d\nVR,QR=F.dp(P,N,3,100,True)\ndef f():\n    V,Q=F.dp(P,N,3,100,True); pol=F.greedy(Q); F.rollout(P,P,pol,0,V,Q,3,3,D,100,1,0)\nbest(f)"
for D in (10,20,40,80): o[f'fast{D}']=go(10,f%D)
json.dump(o,open(sys.argv[2],'w')); print(o)
