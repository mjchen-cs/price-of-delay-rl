"""Table 2 of the paper. usage: main_table.py results results/curves out.tex"""
import json,sys,numpy as np
C,CU,OUT=sys.argv[1:4]; K=(10**7,10**8,10**9)
def load(f,ix,pick=None,ren={}):
    g={}
    for e in json.load(open(f)):
        if pick is not None and e[1]!=pick: continue
        g.setdefault((ren.get(e[ix[0]],e[ix[0]]),e[0],e[ix[1]]),[]).append(e[ix[2]]/e[0]**.5)
    return g
R=(2,3,5); T=(1,2,4); S={'adapt':'first','adapt2':'ada'}; r={'ada1':'first','ada2':'ada'}
E=[('Separation, $D=16$',{**load(C+'/separation_adaptive.json',T,ren=S),**load(CU+'/ucb_sep.json',T)}),
   (r'Random MDP, $\rho=0.1$',{**load(C+'/random_mdp_rho01.json',R,ren=r),**load(CU+'/ucb_rand.json',R,.1)}),
   (r'Tracking, $D=10$',{**load(C+'/tracking.json',T,ren=r),**load(CU+'/ucb_track.json',T),**load(CU+'/first_track.json',T,ren={'ada2':'first'})})]
OM={'separation':1,'random':8,'tracking':10}
for (_,g),t in zip(E,OM):
    for e in json.load(open(C+'/openmem.json')):
        if e[0]==t and e[2]==OM[t] and e[1] in K: g.setdefault(('open',e[1],e[3]),[]).append(e[5]/e[1]**.5)
    for e in json.load(open(C+'/openmem_auto.json')):
        if e[0]==t and e[1] in K: g.setdefault(('auto',e[1],e[3]),[]).append(e[5]/e[1]**.5)
def w(g,m,k): v=max((g[x] for x in g if x[0]==m and x[1]==k),key=np.mean); return np.mean(v),np.std(v,ddof=1)/len(v)**.5
M=[('ucbvi',r'\ucb{}'),('union',r'\mvp{}'),('ada',r'\alg{} (ours)'),('open',r'\opm{} (ours)'),('auto',r'\opm{}, chosen $m$'),('first',r'\alg{}, first moment'),('trunc',r'\alt{} (oracle)')]; o=[]
best={(i,k):min(w(g,m,k)[0] for m in('ucbvi','union','first','ada','open','auto')) for i,(_,g) in enumerate(E) for k in K}
for m,n in M:
    c=[]
    for i,(_,g) in enumerate(E):
        for k in K: a,b=w(g,m,k); s=f'{a:.2f}'; c.append((r'\textbf{'+s+'}' if m!='trunc' and a<=best[i,k] else s)+r'{\scriptsize$\pm$'+f'{b:.2f}'+'}')
    if m=='first': o.append(r'\midrule')
    o.append(n+' & '+' & '.join(c)+r'\\')
open(OUT,'w').write(r'\begin{tabular}{l'+'ccc'*3+r'}\toprule'+'\n & '+' & '.join(r'\multicolumn{3}{c}{'+n+'}' for n,_ in E)+r'\\'+'\n'+r'\cmidrule(lr){2-4}\cmidrule(lr){5-7}\cmidrule(lr){8-10}'+'\nMethod & '+' & '.join(f'$10^{{{len(str(k))-1}}}$' for _ in E for k in K)+r'\\\midrule'+'\n'+'\n'.join(o)+'\n'+r'\bottomrule\end{tabular}'); print(open(OUT).read())
