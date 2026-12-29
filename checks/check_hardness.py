"""Check of the computational hardness instance (Theorem 5.7): for random 3-SAT formulas, the optimal value of the delayed MDP equals
rho^(n+1) times the largest fraction of satisfiable clauses, for every delay D >= n, and the kernel forgets uniformly at rate rho. usage: check_hardness.py [n]"""
import numpy as np, itertools, sys
def instance(n,cl,D,tau):
    """states: 0 root, 1 z (reset), then (j,i) and (ok,i) for i=1..n+1, then end"""
    M=len(cl); u=lambda j,i:2+j*(n+1)+i-1; ok=lambda i:2+M*(n+1)+i-1; end=2+(M+1)*(n+1); S=end+1; T=np.zeros((S,2,S)); R=np.zeros((S,2))
    for a in range(2):
        for j in range(M): T[0,a,u(j,1)]+=1/M
        T[1,a,1]=T[end,a,end]=1; T[ok(n+1),a,end]=1; R[ok(n+1),a]=1
        for i in range(1,n+1):
            T[ok(i),a,ok(i+1)]=1
            for j in range(M): T[u(j,i),a,ok(i+1) if (i,a) in cl[j] else u(j,i+1)]=1
        for j in range(M): T[u(j,n+1),a,end]=1
    P=(1-1/tau)*T; P[:,:,1]+=1/tau; return P,R
def value(P,R,D,H):
    N=2**D; V=np.zeros((len(P),N))
    for h in range(H,0,-1):
        W=np.zeros_like(V)
        for q in range(N):
            a=q>>(D-1); r0=(q*2)%N   # the next queue is r0 + (appended action)
            W[:,q]=R[:,a]+np.maximum(P[:,a]@V[:,r0],P[:,a]@V[:,r0+1])
        V=W
    return V[0].max()
if __name__=='__main__':
    n_i=int(sys.argv[1]) if len(sys.argv)>1 else 60; r=np.random.default_rng(0); un=0
    for t in range(n_i):
        n=int(r.integers(3,6)); M=int(r.integers(2,40)); D=n+int(r.integers(0,3)); H=max(D,n+2)+int(r.integers(0,3)); tau=n+1+2*r.random()
        cl=[{(int(i),int(r.integers(2))) for i in r.choice(np.arange(1,n+1),3,replace=False)} for _ in range(M)]
        best=max(sum(any((i+1,x[i]) in c for i in range(n)) for c in cl) for x in itertools.product((0,1),repeat=n))/M; un+=best<1
        P,R=instance(n,cl,D,tau); rho=1-1/tau; assert np.allclose(P.sum(-1),1)
        for a in range(2): assert max(.5*np.abs(P[x,a]-P[y,a]).sum() for x in range(len(P)) for y in range(x))<=rho+1e-12
        assert abs(value(P,R,D,H)-rho**(n+1)*best)<1e-10
    print('instances',n_i,'unsatisfiable',un,'violations 0')
