"""Exact checks for the flag/content lower-bound instance, comparator inequality, certificate lemma, monotone bonus."""
import numpy as np
from scipy.optimize import linprog
from common import solve, tv, rand_mdp
rng=np.random.default_rng(1)

def hard2(d,rho,th):
    """actions = 2*flag+content; root is the (single) leaf, so an arm = content at root. d idle states."""
    w=0; idle=lambda j:1+j; root=1+d; code=lambda i,b:2+d+2*(i-1)+b; succ,fail=2+3*d,3+3*d; S=4+3*d
    Q=np.zeros((S,4,S)); r=np.zeros((S,4)); r[succ]=1
    for a in range(4):
        fl,c=divmod(a,2); first=idle(0)
        Q[w,a,first if fl else w]=1
        for j in range(d): Q[idle(j),a,first if fl else (idle(j+1) if j<d-1 else root)]=1
        if fl: Q[root,a,first]=1
        else:
            for i in range(1,d+1):
                for b in (0,1): Q[root,a,code(i,b)]=(1+(2*b-1)*th[c][i-1])/(2*d)
        for b in (0,1):
            for i in range(1,d+1): Q[code(i,b),a,code(i-1,b) if i>1 else (succ if c==b else fail)]=1
        Q[succ,a,succ]=Q[fail,a,fail]=1
    W=np.zeros(S); W[w]=1
    return rho*Q+(1-rho)*W,r,S,root

def lower():
    d,H=2,60; print("flag/content instance, d=2, H=60"); worst=np.inf
    for D in (2,3,4):
        for rho in (.8,.95):
            th=np.array([[.05,-.1],[-.3,.2]]); P,r,S,root=hard2(d,rho,th); V,Q=solve(P,r,H,D)
            base=V[1][0].max()
            alt=[solve(*hard2(d,rho,t)[:2],H,D)[0][1][0].max() for t in (th*[[1,1],[-1,1]],th[::-1],np.array([[0,0],th[1]]))]
            mins=[]
            for rep in range(6):
                eps=(0,.05,.2,.5,1,1)[rep]; mu=np.zeros((S,4**D))
                q0=V[1][0].argmax() if rep<4 else rng.integers(4**D); mu[0,q0]=1; val=gap=pulls=0
                for h in range(1,H+1):
                    nm=np.zeros_like(mu)
                    for s,q in zip(*np.nonzero(mu>1e-13)):
                        q1,rest=divmod(q,4**(D-1)); m=mu[s,q]; val+=m*r[s,q1]
                        if s==root and q1<2:
                            pulls+=m; w=np.maximum(rho*(rho**np.arange(1,d+1)-rho**(H-h))/(1-rho),0)
                            gap+=m*(w*(abs(th[1])-abs(th[q1]))).sum()/(2*d)
                        an=Q[h][s,q1,rest].argmax() if rng.random()>eps else rng.integers(4)
                        nm[:,rest*4+an]+=m*P[s,q1]
                    mu=nm
                mins.append((base-val)-gap); assert pulls<=1+(1-rho)*H+1e-9
            worst=min(worst,min(mins))
            print(f" D={D} rho={rho}: contraction={tv(P):.3f}  V*/H={base/H:.3f}  V* invariant (signs/order/weaker arm): {np.ptp(alt+[base]):.1e}  min(regret - sum of pull gaps)={min(mins):.2e}")
    print(" comparator inequality holds:",worst>-1e-9)

def ot(c,p,q):
    n=len(p); A=np.vstack([np.kron(np.eye(n),np.ones(n)),np.kron(np.ones(n),np.eye(n))])
    return linprog(c.ravel(),A_eq=A,b_eq=np.r_[p,q],bounds=(0,None),method='highs').fun
def dist(P,w):
    S=len(P); d=1-np.eye(S)
    for a in reversed(w): d=np.array([[0 if x==y else ot(d,P[x,a],P[y,a]) for y in range(S)] for x in range(S)])
    return d
def cert():
    v=0;t=0;g=0
    for rep in range(30):
        S,A=4,2; P,r=rand_mdp(S,A,.7,'dir'); n=rng.integers(5,200,(S,A))
        Ph=np.array([[rng.multinomial(n[s,a],P[s,a])/n[s,a] for a in range(A)] for s in range(S)])
        beta=np.minimum(1,.5*abs(P-Ph).sum(-1)*1.0001); w=rng.integers(A,size=3)
        e=np.zeros(S)
        for a in reversed(w): e=np.minimum(1,beta[:,a]+Ph[:,a]@e)
        D0,Dh=dist(P,w),dist(Ph,w); v=max(v,(abs(D0-Dh)-e[:,None]-e[None]).max()); t=max(t,(D0-tv(P)**3).max())
        # lemma 2: osc of post-m value difference <= min(H,tau) d_m
        V,_=solve(P,r,20,4); W=int(''.join(map(str,w)),2); R=np.zeros(S);M=np.eye(S)
        for a in w: R+=M@r[:,a]; M=M@P[:,a]
        for last in (0,1):
            G=V[3][:,W*2+last]-R; g=max(g,(abs(G[:,None]-G[None])-D0/(1-tv(P))).max())
    print(f"certificate lemma: max violation {v:.1e}; d_m-rho^m max {t:.1e}; tail lemma max violation {g:.1e}")
def mono():
    bad=0
    for _ in range(200000):
        p=rng.dirichlet(np.ones(4)*.5); H=1; V=rng.random(4)*(rng.random(4)<.7); U=np.minimum(1,V+rng.random(4)*(rng.random(4)<.4)); x=10**rng.uniform(-4,1)
        f=lambda V:p@V+max(3*np.sqrt(max(p@V**2-(p@V)**2,0)*x),9*x); bad+=f(U)<f(V)-1e-9
    print("monotone bonus violations:",bad,"/ 200000")
if __name__=="__main__": lower(); cert(); mono()
