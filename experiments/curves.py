"""Exp 8. (i) Cumulative-regret curves on fixed instances, (ii) UCBVI-Delayed baseline (Hoeffding bonus c1*H*sqrt(L/n) on the augmented MDP) and
the first-moment certificate, on the gap grids of the main experiments. Works on modified copies of tracking.py / random_mdp.py / separation_adaptive.py.
usage: curves.py out_folder code_folder"""
import sys,os,subprocess
OUT,SRC=map(os.path.abspath,sys.argv[1:3]); os.makedirs(OUT,exist_ok=True)
def variant(name,src,sub,code):
    out=f'{OUT}/{name}.json'
    if os.path.exists(out): return
    d=f'{OUT}/src_{name}'; os.makedirs(d,exist_ok=True); s=open(f'{SRC}/{src}').read()
    for a,b in sub: assert s.count(a)==1,(name,a,s.count(a)); s=s.replace(a,b)
    open(f'{d}/{src}','w').write(s); print(name,flush=True); subprocess.run([sys.executable,'-c',code,out],cwd=d,check=True)
def go(mod,jobs): return f"""
import sys,json; from {mod} import *
if __name__=='__main__':
    with Pool(4) as p: json.dump(p.map(run,{jobs},chunksize=1),open(sys.argv[1],'w'))"""
CUR=('reg+=gap*m; k+=m','reg+=gap*m; k+=m; cur.append((k,float(reg)))'); K9=10**9; G='(.125,.25,.5,1.,2.)'
P='G,R,A,D,H,RHO=4,4,2,10,20,.2'
tU=[("code={'union':1,'ada2':2,'trunc':3}[me]","code={'union':1,'ada2':2,'trunc':3,'ucbvi':4}[me]"),('b0=b\n','b0=b\n                        if meth==4: b=C1*H*np.sqrt(LU/n)\n'),('if meth>1:','if meth in (2,3):')]
tC=[("us=0\n","us=0; cur=[]\n"),CUR,('float(reg),float(us)','float(reg),cur')]
rU=[("b0=b\n","b0=b\n            if me=='ucbvi': b=C1*H*np.sqrt(np.broadcast_to(L/n,v.shape)).copy()\n"),("if me!='union':","if me not in('union','ucbvi'):")]
rC=[("lev=None\n","lev=None; cur=[]\n"),CUR,('float(reg),float(cnt[0])','float(reg),cur')]
sC=[('k=0; reg=0\n','k=0; reg=0; cur=[]\n'),('k+=t\n','k+=t; cur.append((k,float(reg)))\n'),('return K,me,gm,seed,reg','return K,me,gm,seed,float(reg),cur')]
M="('ada2','union','trunc')"
for D in (8,16): variant(f'cur_sep{D}','separation_adaptive.py',sC+[('1.0,16; H=D+1',f'1.0,{D}; H=D+1')],go('separation_adaptive',f"[({K9},m,.4,s) for m in ('adapt2','union','trunc') for s in range(30)]"))
for r in (0.,.1,.5): variant(f'cur_rand{r}','random_mdp.py',rC,go('random_mdp',f"[({K9},{r},m,.5,s) for m in {M} for s in range(100,130)]"))
for D in (6,8,10): variant(f'cur_track{D}','tracking.py',tC+[(P,P.replace(',10,20',f',{D},20'))],go('tracking',f"[({K9},m,1.,s) for m in {M} for s in range(200,230)]"))
variant('ucb_rand','random_mdp.py',rU,go('random_mdp',f"[(K,r,'ucbvi',l,s) for K in (10**7,10**8,10**9) for r in (.1,.5) for l in {G} for s in range(100,130)]"))
variant('ucb_track','tracking.py',tU,go('tracking',f"[(K,'ucbvi',l,s) for K in (10**7,10**8,10**9) for l in {G} for s in range(200,230)]"))
variant('first_track','tracking.py',[('+er[gn,i,w]+er[gn,j,w])**2','+er[gn,i,w]+er[gn,j,w])')],go('tracking',f"[(K,'ada2',l,s) for K in (10**7,10**8,10**9) for l in {G} for s in range(200,230)]"))
sU=[("idx=np.where(n[:,None]>0","bo=C1*H*np.sqrt(np.broadcast_to(LD/nn,bo.shape)) if me=='ucbvi' else bo\n        idx=np.where(n[:,None]>0")]
variant('ucb_sep','separation_adaptive.py',sU,go('separation_adaptive',"[(K,'ucbvi',g,s) for K in (10**7,10**8,10**9) for g in (.1,.2,.4,.8) for s in range(100)]"))
print('done')
