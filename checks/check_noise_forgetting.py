"""Noise-forgetting (Assumption 4.1): deterministic reference g moved by the action + contracting noise e. Uniform mixing fails."""
import numpy as np
from common import tv,solve
rng=np.random.default_rng(3)
nG,nE,A=4,3,2; S=nG*nE; w1=w2=w3=0; bad=0
for rep in range(40):
    rho=rng.choice([.3,.6,.85]); P=np.zeros((S,A,S))
    for g in range(nG):
        for a in range(A):
            g2=(g+a)%nG; mu=rng.dirichlet(np.ones(nE)); perm=rng.permutation(nE)
            for e in range(nE):
                P[g*nE+e,a,g2*nE+np.arange(nE)]=(1-rho)*mu; P[g*nE+e,a,g2*nE+perm[e]]+=rho
    r=(rng.random((S,A))<.4)*1.; H,D=40,int(rng.choice([2,4,6])); tau=1/(1-rho); V,Q=solve(P,r,H,D); assert abs(tv(P)-1)<1e-9
    comp=lambda X:X.reshape(nG,nE,-1); sp=max(np.ptp(comp(V[h]),axis=1).max() for h in range(1,H+1)); w1=max(w1,sp/tau)
    for m in range(1,D+1):
        R=np.zeros((S,A**D))
        for q in range(A**D):
            M=np.eye(S)
            for j in range(m): a=(q>>(D-1-j))&1; R[:,q]+=M@r[:,a]; M=M@P[:,a]
        w2=max(w2,np.ptp(comp(V[5]-R),axis=1).max()/(rho**m*tau))
    for pol in range(3):   # optimal / perturbed / random policy: sum of variances bound of Lemma 4.4(b)
        q0=V[1][0].argmax(); mu=np.zeros((S,A**D)); mu[0,q0]=1; tot=0; val=0
        for h in range(1,H+1):
            nm=np.zeros_like(mu); W=V[h+1]
            for s,q in zip(*np.nonzero(mu)):
                q1,rest=divmod(q,A**(D-1)); an=Q[h][s,q1,rest].argmax() if rng.random()>[0,.2,1][pol] else rng.integers(A)
                nq=rest*A+an; p=P[s,q1]; tot+=mu[s,q]*(p@W[:,nq]**2-(p@W[:,nq])**2); val+=mu[s,q]*r[s,q1]; nm[:,nq]+=mu[s,q]*p
            mu=nm
        w3=max(w3,tot/(tau**2+2*tau*(2*H+V[1][0].max()-val)))
print(f"uniform contraction coefficient = 1 in all instances; ratios (must be <=1): component span {w1:.3f}, tail {w2:.3f}, sum of variances {w3:.3f}")
