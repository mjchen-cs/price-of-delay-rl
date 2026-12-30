"""Exact checks of Appendix H on small random instances: (1) max_a J(a) <= V* <= max_a J(a)+H*eps, V* by enumeration over the augmented MDP;
(2) optimism of the plan; (3) the on-policy decomposition; (4) the plan maximizes the optimistic value over all action sequences;
(5) block sums of the conditional variances are at most range^2/4. usage: check_openmem.py [n]"""
import os,sys,itertools,numpy as np
sys.path.insert(0,os.path.join(os.path.dirname(os.path.abspath(__file__)),'..','experiments'))
import openmem as O
O.C1,O.C2=3.,15.
def inst(g):
    G=int(g.integers(1,3)); E=int(g.integers(2,4)); S=G*E; P=np.zeros((S,2,S)); rho=g.choice([0,.2,.5,.8]); step=g.integers(0,G,size=(G,2))
    for c in range(G):
        for a in range(2):
            mu=g.dirichlet(np.ones(E)*.6)
            for e in range(E): P[c*E+e,a,step[c,a]*E:step[c,a]*E+E]=(1-rho)*mu+rho*g.dirichlet(np.ones(E)*.4)
    return P,g.random((S,2)),np.repeat(np.arange(G),E)
def vstar(P,r,D,H):
    S,A=r.shape; n=A**D; V=np.zeros((S,n)); q=np.arange(n); a=q//(n//A); t=(q%(n//A))*A
    for h in range(H): V=r[:,a]+np.stack([np.einsum('xqy,yq->xq',P[:,a],V[:,t+c]) for c in range(A)]).max(0)
    return V[0].max()
def true_phi(P,r,m):
    f=[r]
    for j in range(m): f.append((P.reshape(-1,len(r))@f[-1]).reshape(len(r),-1))
    return f
ix=lambda v:int(''.join(map(str,v)),2)

n0=0 if __name__!='__main__' else int(sys.argv[1]) if len(sys.argv)>1 else 400; bad=[0]*5; ev=0
for sd in range(n0):
    g=np.random.default_rng(sd); P,r,c=inst(g); S,A=r.shape; D=int(g.integers(1,5)); m=int(g.integers(1,D+1)); H=int(g.integers(D,8)); ph=true_phi(P,r,m)
    seqs=list(itertools.product(range(A),repeat=H)); J=np.array([O.value(P,r,s,0) for s in seqs]); eps=max(np.ptp(ph[m][c==b],0).max() for b in set(c)); v=vstar(P,r,D,H); bad[0]+=not J.max()-1e-9<=v<=J.max()+H*eps+1e-9
    v5=tuple(g.integers(0,2,size=m+1)); W=[ph[j][:,ix(v5[m-j:])] for j in range(m+1)]; f=[P[:,v5[m-j]] for j in range(1,m+1)]   # f[j-1]: transition at distance j from the end
    for j1 in range(m):
        for j2 in range(j1+1,m+1):
            l=np.eye(S); tot=np.zeros(S)
            for j in range(j2,j1,-1): tot+=l@(f[j-1]@W[j-1]**2-(f[j-1]@W[j-1])**2); l=l@f[j-1]
            rg=max(np.ptp(W[j1][c==b]) for b in set(c)); bad[4]+=(tot>rg*rg/4+1e-9).any() or not np.allclose(tot,l@W[j1]**2-(l@W[j1])**2)
    N=g.integers(0,g.choice([3,30,3000,300000]),size=(S,A)); M=np.array([[g.multinomial(N[x,a],P[x,a]) for a in range(A)] for x in range(S)]).astype(float); Ph=np.where(N[...,None]>0,M/np.maximum(N,1)[...,None],1/S)
    pt=O.predict(Ph,r,N,m,S); lab,nxt=O.classes(M); assert all(len(set(c[lab==b]))==1 for b in set(lab))
    seq,val=O.plan(pt,lab,nxt,m,H,0)
    def Jt(a):
        b=lab[0]; x=sum(pt[t][0,ix(a[:t+1])] for t in range(m))
        for h in range(H-m): x+=pt[m][lab==b,ix(a[h:h+m+1])].min() if b>=0 else 1.; b=nxt[b,a[h]] if b>=0 else -1
        return x
    bad[3]+=abs(max(map(Jt,seqs))-val)>1e-9 or abs(Jt(seq)-val)>1e-9
    if not all((pt[j]>=ph[j]-1e-9).all() for j in range(m+1)): continue
    ev+=1; bad[1]+=val<J.max()-H*eps-1e-9
    l=np.zeros((S,2)); l[0,1]=1; b=lab[0]; gap=sum((pt[t]-ph[t])[0,ix(seq[:t+1])] for t in range(m)); inc=0.
    for h in range(H-m):
        gap+=l.sum(1)@(pt[m]-ph[m])[:,ix(seq[h:h+m+1])]; inc=l[:,0].sum(); a=seq[h]; b=nxt[b,a] if b>=0 else -1
        l=np.stack([P[:,a].T@l[:,f] for f in (0,1)],1); w=lab==b; l[:,0]+=l[:,1]*~w; l[:,1]*=w
    bad[2]+=val-O.value(P,r,seq,0)>gap+H*inc+1e-9
if __name__=='__main__': print(f'{n0} instances, predictions optimistic in {ev}; violations: V* {bad[0]}, optimism {bad[1]}, decomposition {bad[2]}, planner {bad[3]}, block variances {bad[4]}')
