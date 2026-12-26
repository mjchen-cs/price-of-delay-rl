"""LaTeX tables of the appendix from the raw results. usage: appendix_tables.py results results/ablation out.tex"""
import json,sys,numpy as np
C,AB,OUT=sys.argv[1:4]; NM={'union':r'\mvp{}','ada2':r'\alg{}','adapt2':r'\alg{}','adapt':r'\alg{}, first moment','ada1':r'\alg{}, first moment','trunc':r'\alt{}'}
def load(f,ix,root=C):  # -> {(x,method,gap):array over seeds}
    g={}
    for r in json.load(open(f'{root}/{f}')): g.setdefault((r[ix[0]],r[ix[1]],r[ix[2]]),{})[r[ix[3]]]=r[ix[4]]
    return {k:np.array([v[s] for s in sorted(v)]) for k,v in g.items()}
SEP,RND,TRK=(0,1,2,3,4),(0,2,3,4,5),(0,1,2,3,4)
o=[]; ms=lambda v:f"{v.mean():.2f} ({v.std(ddof=1)/len(v)**.5:.2f})"
def full(z,meth,xs,xl,gaps,gl,norm,cap,lab):
    o.append(r'\begin{table}[p]\centering\small\setlength{\tabcolsep}{4pt}'+'\n'+rf'\caption{{{cap}}}\label{{{lab}}}'+'\n'+r'\begin{tabular}{ll'+'c'*len(xs)+r'}\toprule'+'\n'+'Method & '+gl+' & '+' & '.join(xl)+r'\\\midrule')
    for i,m in enumerate(meth):
        if i: o.append(r'\midrule')
        for g in gaps:
            c=[]
            for x in xs:
                v=z[(x,m,g)]/norm(x); best=max(gaps,key=lambda h:z[(x,m,h)].mean()); s=ms(v); c.append(r'\textbf{'+s+'}' if g==best else s)
            o.append(f"{NM[m]} & ${g:g}$ & "+' & '.join(c)+r'\\')
    o.append(r'\bottomrule\end{tabular}\end{table}'+'\n')
def boot(z,x,m,gaps,n=10000):
    r=np.random.default_rng(0); a=np.stack([z[(x,m,g)] for g in gaps]); b=np.stack([z[(x,'union',g)] for g in gaps]); I=r.integers(a.shape[1],size=(n,a.shape[1]))
    q=a[:,I].mean(-1).max(0)/b[:,I].mean(-1).max(0); return a.mean(1).max()/b.mean(1).max(),*np.quantile(q,[.025,.975])
K=[10**i for i in range(5,10)]; KL=[f'$K=10^{{{i}}}$' for i in range(5,10)]; G5=[.125,.25,.5,1.,2.]; rt=lambda x:x**.5
s1=load('separation.json',SEP); s2=load('separation_adaptive.json',SEP); r1=load('random_mdp_rho01.json',RND); r5=load('random_mdp_rho05.json',RND); t=load('tracking.json',TRK)
bold=' Bold: largest mean over the grid, the value reported in the main text.'
gs=sorted({k[2] for k in s1}); Ds=sorted({k[0] for k in s1})
o.append(r'\subsection{Results for each reward gap}\label{app:gaps}'+'\n'+r'\Cref{tab:g1,tab:g2,tab:g3,tab:g4,tab:g5} list the mean regret for every gap of the grids. For small gaps the regret is small because every action is nearly optimal, and for large gaps it is small because the best action is found quickly. The worst case lies in between, unless it is at the edge of the grid. The position of the worst gap differs between methods: a method with wider confidence intervals needs a larger gap to separate actions.'+'\n')
full(s1,['union','trunc'],Ds,[f'$D={d}$' for d in Ds],gs,'$g$',lambda x:1,r'Separation instance, $K=10^5$, 40 seeds: mean regret (standard error) for each gap; compare \cref{fig}(a).'+bold,'tab:g1')
full(s2,['union','adapt2','adapt','trunc'],K,KL,sorted({k[2] for k in s2}),r'$\lambda$',rt,r'Separation instance, $D=16$, 100 seeds: mean regret divided by $\sqrt K$ for each gap $g=\lambda\sqrt{AL_D/K}$.'+bold,'tab:g2')
full(r1,['union','ada2','ada1','trunc'],K,KL,G5,r'$\lambda$',rt,r'Random MDPs, $\rho=0.1$, 30 seeds: mean regret divided by $\sqrt K$ for each gap.'+bold,'tab:g3')
full(r5,['union','ada2','trunc'],K,KL,G5,r'$\lambda$',rt,r'Random MDPs, $\rho=0.5$, 30 seeds: mean regret divided by $\sqrt K$ for each gap.'+bold,'tab:g4')
full(t,['union','ada2','trunc'],K,KL,G5,r'$\lambda$',rt,r'Remote tracking, 30 seeds: mean regret divided by $\sqrt K$ for each gap.'+bold,'tab:g5')
# bootstrap
o.append(r'\begin{table}[p]\centering\small\setlength{\tabcolsep}{4pt}\caption{Ratio of the largest mean regret to that of \mvp{}, with paired bootstrap $95\%$ intervals ($10^4$ resamples of the seeds).}\label{tab:boot}'+'\n'+r'\begin{tabular}{llccccc}\toprule Task & Method & '+' & '.join(KL)+r'\\\midrule')
for nm,z,mm in ((r'Random, $\rho=0.1$',r1,('ada2','trunc')),(r'Random, $\rho=0.5$',r5,('ada2','trunc')),('Tracking',t,('ada2','trunc'))):
    for m in mm:
        q=[boot(z,x,m,G5) for x in K]; o.append(f'{nm} & {NM[m]} & '+' & '.join(f'{a:.2f} [{b:.2f}, {c:.2f}]' for a,b,c in q)+r'\\')
o.append(r'\bottomrule\end{tabular}\end{table}'+'\n')
open(OUT,'w').write('\n'.join(o)); 
# ablations: printed for the text and saved for the figure
def worst(z,x,m): v=max((z[(x,m,g)] for g in G5),key=np.mean)/x**.5; return float(v.mean()),float(v.std(ddof=1)/len(v)**.5)
import os; S={}
for n in ('track_D2','track_D4','track_D6','track_D8','rand_rho0.0','rand_rho0.05','rand_rho0.2','rand_rho0.3','rand_rho0.4','rand_rho0.7','track_beta.25','track_beta1.','track_beta2.','track_c.5','track_c2.'):
    if not os.path.exists(f'{AB}/{n}.json'): continue
    z=load(n+'.json',RND if n[0]=='r' else TRK,AB)
    for x in sorted({k[0] for k in z}):
        for m in sorted({k[1] for k in z}): S[f'{n}|{x}|{m}']=worst(z,x,m)+(tuple(map(float,boot(z,x,m,G5))) if (x,'union',.5) in z and m!='union' else ())
for n,z in (('rand_rho0.1',r1),('rand_rho0.5',r5),('track_D10',t)):
    for x in (10**8,10**9):
        for m in ('union','ada2','trunc'): S[f'{n}|{x}|{m}']=worst(z,x,m)+(tuple(map(float,boot(z,x,m,G5))) if m!='union' else ())
json.dump(S,open(f'{AB}/summary.json','w'),indent=0)
for k,v in S.items(): print(k,' '.join('%.2f'%q for q in v))
