"""Exp 7. Additional sweeps for the appendix. Every variant is a copy of random_mdp.py / tracking.py with changed parameters
(separate copies, because numba caches compiled code with the constants of the file).
usage: ablation.py out_folder code_folder"""
import sys,os,re,subprocess,json
OUT,SRC=map(os.path.abspath,sys.argv[1:3]); os.makedirs(OUT,exist_ok=True); GAPS='.125,.25,.5,1,2'
def variant(name,src,sub,code):
    out=f'{OUT}/{name}.json'
    if os.path.exists(out): return
    d=f'{OUT}/src_{name}'; os.makedirs(d,exist_ok=True); s=open(f'{SRC}/{src}').read()
    for a,b in sub: assert s.count(a)==1,(name,a); s=s.replace(a,b)
    open(f'{d}/{src}','w').write(s); print(name,flush=True); subprocess.run([sys.executable,'-c',code,out],cwd=d,check=True)
def tr(Ks,ms): return f"""
import sys,json; from tracking import *
if __name__=='__main__':
    jobs=[(K,m,l,s) for K in {Ks} for m in {ms} for l in ({GAPS}) for s in range(200,230)]
    with Pool(4) as p: json.dump(p.map(run,jobs,chunksize=1),open(sys.argv[1],'w'))"""
def rm(rho): return f"""
import sys,json; from random_mdp import *
if __name__=='__main__':
    jobs=[(10**9,{rho},m,l,s) for m in ('ada2','union','trunc') for l in ({GAPS}) for s in range(100,130)]
    with Pool(4) as p: json.dump(p.map(run,jobs,chunksize=1),open(sys.argv[1],'w'))"""
ALL=('ada2','union','trunc'); P='G,R,A,D,H,RHO=4,4,2,10,20,.2'; C='C1,C2,IOTA,CB=1.,.05,1.,.5'
for D in (2,4,6,8): variant(f'track_D{D}','tracking.py',[(P,P.replace(',10,20',f',{D},20'))],tr([10**9],ALL))
for r in (0.,.05,.2,.3,.4,.7): variant(f'rand_rho{r}','random_mdp.py',[],rm(r))
for b in ('.25','1.','2.'): variant(f'track_beta{b}','tracking.py',[(C,f'C1,C2,IOTA,CB=1.,.05,1.,{b}')],tr([10**8,10**9],('ada2',)))
for c in ('.5','2.'): variant(f'track_c{c}','tracking.py',[(C,f'C1,C2,IOTA,CB={c},{float(c)**2*.05},1.,.5')],tr([10**9],ALL))
print('done')
