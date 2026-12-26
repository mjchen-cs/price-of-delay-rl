"""Numerical checks of the lemmas and of the lower-bound instance (exact DP, no learning)."""
import numpy as np
rng=np.random.default_rng(0)

def tv(P): # max_a max_{s,s'} TV, P[s,a,s']
    return max(0.5*np.abs(P[s,a]-P[t,a]).sum() for a in range(P.shape[1]) for s in range(P.shape[0]) for t in range(s))

def solve(P,r,H,D):
    """Constant-delay value: V[h][s, q], q = queue a_h..a_{h+D-1} (first action most significant)."""
    S,A,_=P.shape; V=[None]*(H+2); V[H+1]=np.zeros((S,A**D))
    Q=[None]*(H+2)
    for h in range(H,0,-1):
        X=V[h+1].reshape(S,A**(D-1),A)
        q=r[:,:,None,None]+np.einsum('sat,tbc->sabc',P,X)   # s,q1,rest,new action
        Q[h]=q; V[h]=q.max(-1).reshape(S,A**D)
    return V,Q

def rand_mdp(S,A,rho,kind):
    if kind=='perm':
        P=np.zeros((S,A,S))
        for a in range(A): P[np.arange(S),a,rng.permutation(S)]=1
    else: P=rng.dirichlet(np.ones(S)*0.15,size=(S,A))
    return rho*P+(1-rho)*rng.dirichlet(np.ones(S),size=A)[None], (rng.random((S,A))<.3)*1.0

def lemma_checks():
    print("rho  D | max span(V*)/tau | max osc(G)/(rho^m tau) over m | max sum Var /(2 tau (2H)+tau^2), random policies")
    for rho in (.3,.6,.9):
        for D in (2,4,6):
            a=b=c=0
            for rep in range(12):
                S,A,H=5,2,40; P,r=rand_mdp(S,A,rho,'perm' if rep%2 else 'dir'); rr=tv(P); tau=1/(1-rr)
                V,Q=solve(P,r,H,D)
                a=max(a,max(np.ptp(V[h],axis=0).max() for h in range(1,H+1))/tau)
                # G(s,w,t) = V - reward of first m queued steps
                h=5
                for m in range(1,D+1):
                    R=np.zeros((S,A**D))
                    for q in range(A**D):
                        acts=[(q//A**(D-1-j))%A for j in range(D)]; M=np.eye(S)
                        for j in range(m): R[:,q]+=M@r[:,acts[j]]; M=M@P[:,acts[j]]
                    b=max(b,np.ptp(V[h]-R,axis=0).max()/(rr**m*tau))
                # expected sum of Var(P,V*) along a random deterministic policy
                pol=[rng.integers(A,size=(S,A**D)) if rep%3 else None for _ in range(H+2)]
                mu=np.zeros((S,A**D)); mu[0,0]=1; tot=0
                for h in range(1,H+1):
                    nm=np.zeros_like(mu); W=V[h+1]
                    for s,q in zip(*np.nonzero(mu)):
                        q1,rest=divmod(q,A**(D-1))
                        an=pol[h][s,q] if pol[h] is not None else Q[h][s,q1,rest].argmax()
                        nq=rest*A+an; p=P[s,q1]; tot+=mu[s,q]*(p@W[:,nq]**2-(p@W[:,nq])**2); nm[:,nq]+=mu[s,q]*p
                    mu=nm
                c=max(c,tot/(4*tau*H+tau**2))
            print(f"{rho:.1f}  {D} | {a:.3f} | {b:.3f} | {c:.4f}")

def hard(d,rho,thetas):
    """States: w, root, code(i,b), succ, fail. Actions 0,1 = arm choice / code bit; 2 = sync."""
    w,root=0,1; code=lambda i,b:2+2*(i-1)+b; succ,fail=2+2*d,3+2*d
    S=4+2*d; P=np.zeros((S,3,S)); r=np.zeros((S,3)); r[succ]=1
    P[w,:2,w]=1
    for x in [w,root]+[code(i,b) for i in range(1,d+1) for b in (0,1)]: P[x,2,root]=1
    for a in (0,1):
        P[succ,a,succ]=P[fail,a,fail]=1
        for b in (0,1):
            for i in range(1,d+1):
                P[root,a,code(i,b)]=(1+(2*b-1)*thetas[a][i-1])/(2*d)
                P[code(i,b),a,code(i-1,b) if i>1 else (succ if a==b else fail)]=1
    P[succ,2,succ]=P[fail,2,fail]=1
    W=np.zeros(S); W[w]=1
    return rho*P+(1-rho)*W, r, S

def hard_checks():
    print("\nlower-bound instance: d=2 code, constant delay D, rho=0.9 (tau=10), H=200")
    print(" D | contraction coeff | V*(null) | slope dV*/d(gap), gap=mean|theta| | slope/(H)")
    d,H,rho=2,200,.9
    for D in (2,3,5):
        out=[]
        for g in (0,.05,.1):
            P,r,S=hard(d,rho,[(.0,.0),(g,-g)]); V,_=solve(P,r,H,D)
            out.append(V[1][0].max())
        flip=[solve(*hard(d,rho,[(.0,.0),t])[:2],H,D)[0][1][0].max() for t in ((.1,.1),(-.1,.1),(-.1,-.1))]
        print(f"{D:2d} | {tv(P):.3f} | {out[0]:.3f} | {(out[1]-out[0])/.05:.3f}, {(out[2]-out[0])/.1:.3f} | {(out[2]-out[0])/.1/H:.4f} | sign flips give same V*: {np.ptp(flip+[out[2]]):.1e}")

if __name__=="__main__": lemma_checks(); hard_checks()
