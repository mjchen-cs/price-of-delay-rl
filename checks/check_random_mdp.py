"""Random MDPs: coupling bound against exact LP values, validity of the certificate, variance bound."""
import os,sys; sys.path[:0]=[os.path.join(os.path.dirname(os.path.abspath(__file__)),'..','experiments')]
import os; os.environ['OPENBLAS_NUM_THREADS']='1'
import numpy as np, time, random_mdp as R
from scipy.optimize import linprog
rng=np.random.default_rng(0); S,A=R.S,R.A
# 1. dt >= exact d_m; certificate valid: d_m(P) <= dt(Ph)+e+e
P,r=R.env(.5,.3,1); N=np.full((S,A),400.); Ph=np.stack([[rng.multinomial(400,P[s,a]/P[s,a].sum())/400 for a in range(A)] for s in range(S)])
def ot(p,q,c):
    Aeq=np.zeros((2*S,S*S))
    for i in range(S): Aeq[i,i*S:(i+1)*S]=1; Aeq[S+i,i::S]=1
    return linprog(c.ravel(),A_eq=Aeq,b_eq=np.r_[p,q/q.sum()*p.sum()]).fun
def exact(P,w):
    d=1-np.eye(S)
    for a in w[::-1]: d=np.array([[ot(P[x,a],P[y,a],d) if x<y else 0 for y in range(S)] for x in range(S)]); d=d+d.T
    return d
dt=R.couple(P); dh=R.couple(Ph); be=np.minimum(1,R.CB*np.sqrt(S/N))
for w in [(0,),(1,0),(0,1,1)]:
    m=len(w); i=int(''.join(map(str,w)),2); ex=exact(P,w); e=np.zeros(S)
    for a in w[::-1]: e=np.minimum(1,be[:,a]+Ph[:,a]@e)
    print(w,'max d',ex.max().round(4),'coupling-exact min/max',(dt[m][i]-ex).min().round(6),(dt[m][i]-ex).max().round(4),'cert slack min',(dh[m][i]+e[:,None]+e[None]-ex)[~np.eye(S,dtype=bool)].min().round(4))
# 2. Var(f) <= 2 H^2 E d^2, on V* with random queues
V=R.plan(P,r)[0]; bad=0; mx=0
for m in range(1,R.D):
    for _ in range(300):
        w=rng.integers(2**m); t,t0=rng.integers(2**(R.D-m),size=2); f=V[:,w*2**(R.D-m)+t]-V[:,w*2**(R.D-m)+t0]; mu=P[rng.integers(S),rng.integers(A)]
        v=mu@f**2-(mu@f)**2; b=2*R.H**2*mu@dt[m][w]**2@mu; mx=max(mx,v/max(b,1e-30)) if b>1e-20 else mx
print('max Var(f)/(2H^2 E d^2)',mx)
for me in('union','ada2'):
    for K in(10**4,10**9): t=time.time(); print(me,K,R.run((K,.1,me,1.,0)),round(time.time()-t,1))
