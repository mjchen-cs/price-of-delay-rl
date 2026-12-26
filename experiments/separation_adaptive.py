"""Exp 3. Same instance as separation.py, D=16, growing K. 'adapt' = min(union, truncated m=1 + certificate tail); it is NOT told that noise is forgotten.
Certificate: the observed rows of G_i,B_i are deterministic, so TV(P_hat,P) <= iota/n (missing mass), 'adapt' uses the first moment of the certificate, 'adapt2' (final algorithm) the second moment.
usage: separation_adaptive.py out.json"""
import numpy as np, json, sys
from multiprocessing import Pool
A,N,C1,C2,IOTA,D=8,40,1.0,.05,1.0,16; H=D+1; LD=min(D*np.log(A)+IOTA,2*N*IOTA); L1=np.log(A)+IOTA
def run(a):
    K,me,gm,seed=a; rng=np.random.default_rng(seed); g=gm*np.sqrt(A*LD/K); p=np.full(A,.5); p[rng.integers(A)]+=g
    n=np.zeros(A); M=np.zeros((A,2*N)); ns=np.zeros((2*N,A)); nw=np.zeros(A); rew=np.r_[np.ones(N),np.zeros(N)]
    L0=L1 if me=='trunc' else LD
    b=lambda n:np.where(n>0,C2*H*L0/np.maximum(n,1),H); k=0; reg=0
    while k<K:
        V=np.minimum(H,rew[:,None]+np.minimum(b(ns),H)+(H-2)*b(nw).max()); q=M/np.maximum(n,1)[:,None]; nn=np.maximum(n,1)[:,None]
        m=q@V; v=np.maximum(q@V**2-m**2,0); u=lambda L:np.maximum(C1*np.sqrt(v*L/nn),C2*H*L/nn); bo=u(L0)
        if me in('adapt','adapt2'):
            e=np.minimum(1,IOTA/np.maximum(ns,1)); kap=np.minimum(1,2*q@e if me=='adapt' else 2*q@e**2+2*(q@e)**2); bo=np.minimum(bo,u(L1)+C1*H*np.sqrt(kap*LD/nn)+C2*H*LD/nn)   # adapt2: E[(e+e')^2]
        idx=np.where(n[:,None]>0,np.minimum(H,m+bo),H)
        i,j=np.unravel_index((idx+1e-9*rng.random(idx.shape)).argmax(),idx.shape); t=int(min(K-k,max(1,k//60)))
        w=np.r_[np.full(N,p[i]/N),np.full(N,(1-p[i])/N)]; c=rng.multinomial(t,w)
        M[i]+=c; n[i]+=t; ns[:,j]+=c; nw[b(nw).argmax()]+=t*(H-2); reg+=t*(p.max()-p[i]); k+=t
    return K,me,gm,seed,reg
if __name__=="__main__":
    Ks=(10**5,10**6,10**7,10**8,10**9); G=(.1,.2,.4,.8)
    with Pool(4) as P: res=P.map(run,[(K,m,g,s) for K in Ks for m in ('union','adapt','adapt2','trunc') for g in G for s in range(100)],chunksize=4)
    json.dump(res,open(sys.argv[1],'w')); print("D=16, worst-case (over gap) mean regret / sqrt(K), K = 1e5..1e9")
    for m in ('union','adapt','adapt2','trunc'):
        o=[]
        for K in Ks:
            z=max(([x[4]/K**.5 for x in res if x[:3]==(K,m,g)] for g in G),key=np.mean); o.append(f"{np.mean(z):.2f}({np.std(z)/len(z)**.5:.2f})")
        print(m,o)
