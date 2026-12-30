"""Exact check of the optimism lemma for OpenMem with unknown memory (Appendix H.5): for every kernel, every data set and every set of known pairs,
V* <= max_a J(a) + (H+H^2)*eps, where J uses min over the empirical block of phi_m + (H+1)*w_m, w_m is the probability of reaching an unknown pair or an
unseen successor, and eps is the largest probability that two coupled chains of one block differ after m steps without such an event (linear programs).
The exact phi and w are used, which is the hardest case. The memory assumption is NOT imposed. usage: check_unknown_memory.py [n]"""
import os,sys,itertools,numpy as np
from multiprocessing import Pool
from scipy.optimize import linprog
sys.path.insert(0,os.path.join(os.path.dirname(os.path.abspath(__file__)),'..','experiments')); sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
import openmem as O
from check_openmem import vstar,true_phi,ix
def transport(p,q,c):
    I,J=np.nonzero(p)[0],np.nonzero(q)[0]; a,b=len(I),len(J)
    if a==1 or b==1: return float(p[I]@c[np.ix_(I,J)]@q[J])
    M=np.zeros((a+b,a*b))
    for i in range(a): M[i,i*b:(i+1)*b]=1
    for j in range(b): M[a+j,j::b]=1
    return linprog(c[np.ix_(I,J)].ravel(),A_eq=M,b_eq=np.r_[p[I],q[J]],method='highs').fun
def one(sd):
    g=np.random.default_rng(sd); S=int(g.integers(3,7)); A=2; D=int(g.integers(1,4)); m=int(g.integers(1,D+1)); H=int(g.integers(D+1,8)); r=g.random((S,A))**3
    P=np.zeros((S,A,S)); keep=g.choice([0.,.3,1.])
    for x in range(S):
        for a in range(A):
            k=g.choice(S,int(g.integers(1,4)),replace=False); P[x,a,k]=g.dirichlet(np.ones(len(k))*.6)
    if keep<1:   # common part: chains merge faster
        for a in range(A): mu=np.zeros(S); mu[g.choice(S,2,replace=False)]=.5; P[:,a]=keep*P[:,a]+(1-keep)*mu
    N=g.integers(0,g.choice([3,30,300]),size=(S,A)); M=np.array([[g.multinomial(N[x,a],P[x,a]) for a in range(A)] for x in range(S)]).astype(float)
    known=(N>0)&(g.random((S,A))<g.choice([.6,.9,1.])); seen=M>0; lab,nxt=O.classes(M); ph=true_phi(P,r,m)
    Q=np.zeros((S,A,S+1)); Q[:,:,:S]=P*seen*known[:,:,None]; Q[:,:,S]=1-Q[:,:,:S].sum(-1)      # state S: an event has happened
    w=[Q[:,:,S]]
    for j in range(m): f=np.concatenate([w[-1],np.ones((1,w[-1].shape[1]))]); w.append((Q.reshape(S*A,S+1)@f).reshape(S,-1))
    c=1.-np.eye(S+1); c[S]=c[:,S]=0; d={():c}
    for j in range(1,m+1):
        e={}
        for v in itertools.product(range(A),repeat=j):
            t=np.zeros((S+1,S+1))
            for x in range(S):
                for y in range(x):
                    if lab[x]==lab[y]: t[x,y]=t[y,x]=transport(Q[x,v[0]],Q[y,v[0]],np.where(np.isnan(d[v[1:]]),1,d[v[1:]]))
                    else: t[x,y]=t[y,x]=1
            e[v]=t
        d=e
    eps=max([d[v][x,y] for v in d for x in range(S) for y in range(S) if lab[x]==lab[y]]); best=-1.
    for a in itertools.product(range(A),repeat=H):
        J=sum(ph[t][0,ix(a[:t+1])]+(H+1)*w[t][0,ix(a[:t+1])] for t in range(m)); b=lab[0]
        for h in range(H-m):
            if b<0: break
            i=ix(a[h:h+m+1]); J+=(ph[m][lab==b,i]+(H+1)*w[m][lab==b,i]).min(); b=nxt[b,a[h]]
        best=max(best,J)
    V=vstar(P,r,D,H); return V-best-(H+H*H)*eps,V-best,eps
if __name__=='__main__':
    n=int(sys.argv[1]) if len(sys.argv)>1 else 400
    with Pool(4) as p: z=np.array(p.map(one,range(n),chunksize=4))
    print(f'{n} instances, violations {int((z[:,0]>1e-8).sum())}; without the eps term {int((z[:,1]>1e-8).sum())} would fail; eps=0 in {int((z[:,2]<1e-9).sum())}, largest slack {z[:,0].max():.3g}')
