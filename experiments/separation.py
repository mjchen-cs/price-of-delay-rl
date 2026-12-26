"""Exp 1. One stochastic step, then the noise is forgotten: MVP-Delayed (union bound over the queue) vs TruncMem.
Exact optimistic planning (separable instance).  usage: separation.py out.json K seeds"""
import numpy as np, sys, json
from multiprocessing import Pool
A,N,C1,C2,IOTA=8,40,1.0,.05,1.0           # 2N>=D successors, half rewarding; same constants for both methods
def run(a):
    D,method,g,seed,K=a; H=D+1; rng=np.random.default_rng(seed); p=np.full(A,.5); p[rng.integers(A)]+=g
    n=np.zeros(A); M=np.zeros((A,2*N)); ns=np.zeros((2*N,A)); nw=np.zeros(A); rew=np.r_[np.ones(N),np.zeros(N)]
    L=min(D*np.log(A)+IOTA,2*N*IOTA) if method=='union' else np.log(A)+IOTA
    b=lambda n:np.where(n>0,C2*H*L/np.maximum(n,1),H); k=0; reg=0
    while k<K:
        V=rew[:,None]+np.minimum(b(ns),H)+max(0,(H-2))*b(nw).max()          # s', next action
        V=np.minimum(V,H); idx=np.full((A,A),float(H))
        for i in range(A):
            if n[i]:
                q=M[i]/n[i]; m=q@V; v=np.maximum(q@V**2-m**2,0); idx[i]=np.minimum(H,m+np.maximum(C1*np.sqrt(v*L/n[i]),C2*H*L/n[i]))
        i,j=np.unravel_index((idx+1e-9*rng.random(idx.shape)).argmax(),idx.shape); m=min(K-k,max(1,k//100))
        w=np.r_[np.full(N,p[i]/N),np.full(N,(1-p[i])/N)]; c=rng.multinomial(m,w)
        M[i]+=c; n[i]+=m; ns[:,j]+=c; nw[b(nw).argmax()]+=m*max(H-2,1); reg+=m*(p.max()-p[i]); k+=m
    return D,method,g,seed,reg
if __name__=="__main__":
    K,ns_=int(sys.argv[2]),int(sys.argv[3]); G=(.02,.04,.08,.16); Ds=(1,2,4,8,16,32)
    with Pool(4) as P: res=P.map(run,[(D,m,g,s,K) for D in Ds for m in ('union','trunc') for g in G for s in range(ns_)],chunksize=4)
    json.dump(res,open(sys.argv[1],'w')); print("worst-case (over gap) mean regret (s.e.), D =",Ds)
    for m in ('union','trunc'):
        o=[]
        for D in Ds:
            z=max(([x[4] for x in res if x[:3]==(D,m,g)] for g in G),key=np.mean); o.append(f"{np.mean(z):.0f}({np.std(z)/len(z)**.5:.0f})")
        print(m,o)
