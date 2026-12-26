"""Exp 9. Design fixed before running; all results are reported.
(i) tracking task up to K=1e10, including the first-moment certificate;
(ii) tracking task with other numbers of states (G segments, S=9G, D=10) and actions (D=6), K=1e9.
usage: longrun.py out_folder code_folder"""
import sys,os,subprocess
OUT,SRC=map(os.path.abspath,sys.argv[1:3]); os.makedirs(OUT,exist_ok=True)
def variant(name,src,sub,mod,jobs):
    out=f'{OUT}/{name}.json'
    if os.path.exists(out): return
    d=f'{OUT}/src_{name}'; os.makedirs(d,exist_ok=True); s=open(f'{SRC}/{src}').read()
    for a,b in sub: assert s.count(a)==1,(name,a); s=s.replace(a,b)
    open(f'{d}/{src}','w').write(s); print(name,flush=True)
    code=f"""
import sys,json,time; from {mod} import *
if __name__=='__main__':
    t=time.time()
    with Pool(4) as p: json.dump(p.map(run,{jobs},chunksize=1),open(sys.argv[1],'w'))
    print('sec',round(time.time()-t),flush=True)"""
    subprocess.run([sys.executable,'-c',code,out],cwd=d,check=True)
GP='(.125,.25,.5,1.,2.)'; M="('ada2','union','trunc')"; P='G,R,A,D,H,RHO=4,4,2,10,20,.2'
FM=('+er[gn,i,w]+er[gn,j,w])**2','+er[gn,i,w]+er[gn,j,w])')
tr=lambda Ks,m:f"[(K,m,l,s) for K in {Ks} for m in {m} for l in {GP} for s in range(200,230)]"
variant('track_1e10','tracking.py',[],'tracking',tr('(10**10,)',M))
variant('first_1e10','tracking.py',[FM],'tracking',tr('(10**10,)',"('ada2',)"))
variant('first_low','tracking.py',[FM],'tracking',tr('(10**5,10**6)',"('ada2',)"))
for A in (3,4): variant(f'track_A{A}','tracking.py',[(P,f'G,R,A,D,H,RHO=4,4,{A},6,20,.2')],'tracking',tr('(10**9,)',M))
for G in (2,8): variant(f'track_G{G}','tracking.py',[(P,f'G,R,A,D,H,RHO={G},4,2,10,20,.2')],'tracking',tr('(10**9,)',M))
print('done')
