"""LaTeX table of the problem-size experiment. usage: size_table.py results"""
import json,sys,numpy as np
C=sys.argv[1]; G=(.125,.25,.5,1.,2.)
def L(f):
    g={}
    for e in json.load(open(C+'/'+f)):
        if e[0]==K: g.setdefault((e[1],e[2]),{})[e[3]]=e[4]/K**.5
    return {m:np.array([[g[m,l][s] for s in sorted(g[m,l])] for l in G]) for m in('union','ada2','trunc')}
K=10**9; I=np.random.default_rng(0).integers(30,size=(10000,30)); o=[]
def r(n,f,K0=10**9):
    global K; K=K0; z=L(f); B=lambda x:x[:,I].mean(-1).max(0); q=np.quantile(B(z['ada2'])/B(z['union']),[.025,.975]); c=[]
    for m in z: x=z[m][z[m].mean(1).argmax()]; c.append(f'{x.mean():.2f} ({x.std(ddof=1)/30**.5:.2f})')
    o.append(n+' & '+' & '.join(c)+f" & {z['ada2'].mean(1).max()/z['union'].mean(1).max():.2f} [{q[0]:.2f}, {q[1]:.2f}]"+r'\\')
r('$S=18$, $A=2$, $D=10$','longrun/track_G2.json'); r('$S=36$, $A=2$, $D=10$ (default)','tracking.json'); r('$S=72$, $A=2$, $D=10$','longrun/track_G8.json'); o.append(r'\midrule')
r('$S=36$, $A=2$, $D=6$','ablation/track_D6.json'); r('$S=36$, $A=3$, $D=6$','longrun/track_A3.json'); r('$S=36$, $A=4$, $D=6$','longrun/track_A4.json'); o.append(r'\midrule')
r('Default, $K=10^{10}$','longrun/track_1e10.json',10**10)
print('\n'.join(o))
