"""Exact numerical check of every step of the regret proof of FastMem on small random instances (one policy, arbitrary estimated kernel).
Checks: optimism, telescoping bound, planning gap bound, final per-episode bound. usage: check_fastmem.py [n]"""
import numpy as np, itertools, sys
from scipy.optimize import linprog
def coup(p,q,c):
    n=len(p); A=[];b=[]
    for i in range(n): m=np.zeros((n,n)); m[i]=1; A.append(m.ravel()); b.append(p[i])
    for j in range(n): m=np.zeros((n,n)); m[:,j]=1; A.append(m.ravel()); b.append(q[j])
    return linprog(c.ravel(),A_eq=np.array(A),b_eq=b,bounds=(0,None),method='highs').fun
def trial(seed,full=False):
    r=np.random.default_rng(seed); S=3; A=2; D=int(r.integers(2,5)); m=int(r.integers(1,D)); m=D if full else m; H=int(r.integers(D+1,8)); rho=r.choice([0,.2,.5,.9]); nc=r.choice([1,1,2])
    R=r.random((S,A))
    P=np.zeros((S,A,S))
    for a in range(A):
        mu=r.dirichlet(np.ones(S)*.5)
        for s in range(S): P[s,a]=(1-rho)*mu+rho*r.dirichlet(np.ones(S)*.3)
    eps=r.choice([0,.01,.05,.3]); Ph=(1-eps)*P+eps*r.dirichlet(np.ones(S),size=(S,A)); be=.5*np.abs(Ph-P).sum(-1)
    unk=(be>1/H)|(r.random((S,A))<.1); bt=np.where(unk,1.,be)
    Pt=np.zeros((S+1,A,S+1)); Rt=np.ones((S+1,A)); Pt[S,:,S]=1
    for s in range(S):
        for a in range(A):
            if unk[s,a]: Pt[s,a,S]=1
            else: Pt[s,a,:S]=Ph[s,a]; Rt[s,a]=R[s,a]+H*be[s,a]
    # eta = max d_m under P
    d=1-np.eye(S)
    dm={():d}
    for l in range(1,m+1):
        nw={}
        for a in range(A):
            for w,dd in dm.items():
                e=np.zeros((S,S))
                for x in range(S):
                    for y in range(x): e[x,y]=e[y,x]=coup(P[x,a],P[y,a],dd)
                nw[(a,)+w]=e
        dm=nw
    eta=max(v.max() for v in dm.values())
    def DP(P,R,L):
        n=len(R); N=A**L; V=np.zeros((H+2,n,N)); Q=np.zeros((H+2,n,N,A))
        for h in range(H,0,-1):
            for q in range(N):
                a=q//(N//A); r0=(q%(N//A))*A
                for c in range(A): Q[h,:,q,c]=R[:,a]+P[:,a]@V[h+1][:,r0+c]
            V[h]=Q[h].max(-1)
        return V,Q
    VD,_=DP(P,R,D); Vm,_=DP(P,R,m); U,Q=DP(Pt,Rt,m); VsD=VD[1][0].max(); assert Vm[1][0].max()>=VsD-1e-9; assert (U[1:H+1,:S]>=Vm[1:H+1]-1e-9).all()
    act=np.zeros((H+1,S+1,A**m,A)); 
    for h in range(1,H+1):
        for z in range(S+1):
            for w in range(A**m): act[h,z,w,Q[h,z,w].argmax()]=1
    def ev(q,L): return [(q//A**(L-1-i))%A for i in range(L)]
    # sequences: joint of (true state path law given info). state=(s_{h'}, queue) ; start: queue of m actions, h'=1
    w1=int(U[1][0].argmax()); occ={(0,tuple(ev(w1,m))):1.}; tot_g=0; val=0; sb=0; Bnd=0; run=[(s,a) for s in range(S) for a in range(A)]
    H2=2*H
    hp=1; Eg=[];
    # occupancy of true chain for beta sums: computed along
    bvis=np.zeros(H+m+2)
    for h in range(1,H+1):   # virtual time h, info s_{hp}, queue covers a_hp..a_{h+m-1}
        new={}
        g=0
        for (s,q),p in occ.items():
            lt=np.zeros(S+1); lt[s]=1; lz=lt.copy()
            k=h-hp
            for a in q[:k]: lt=np.r_[lt[:S]@P[:,a],0]; lz=lz@Pt[:,a]
            w=0
            for a in q[k:k+m]: w=w*A+a
            pa=np.einsum('z,za->a',lz,act[h,:,w]); 
            if h+m<=H:
                for x in range(S): g+=p*lt[x]*sum(pa[c]*(Q[h,x,w].max()-Q[h,x,w,c]) for c in range(A))
            # reward and beta at time h of true chain
            val+=p*lt[:S]@R[:,q[k]]; bvis[h]+=p*lt[:S]@bt[:,q[k]]
            for c in range(A):
                if pa[c]>0:
                    q2=q+(c,)
                    if h+1-hp>D-m:
                        for y in range(S):
                            if P[s,q2[0],y]>0: new[(y,q2[1:])]=new.get((y,q2[1:]),0)+p*pa[c]*P[s,q2[0],y]
                    else: new[(s,q2)]=new.get((s,q2),0)+p*pa[c]
        if h+1-hp>D-m: hp+=1
        occ=new; Eg.append(g)
    if full: assert max(np.abs(Eg))<1e-9   # m=D: the true state is used, no planning loss
    tele=sum(Eg)+3*H*bvis.sum(); reg=VsD-val; assert reg<=tele+1e-9 and U[1][0].max()-val<=tele+1e-9
    for h in range(1,H-m+1):
        bd=4*H*(eta+2*bvis[h:h+m].sum()+bvis[max(1,h-(D-m)):h].sum()); assert Eg[h-1]<=bd+1e-9,(seed,h,Eg[h-1],bd)
    fin=4*H*H*eta+11*H*D*bvis.sum(); assert tele<=fin+1e-9 or D*8+3>11*D
    return reg,tele,fin,VsD-val if eps==0 else 0, max((Eg[h-1]/(4*H*(eta+2*bvis[h:h+m].sum()+bvis[max(1,h-(D-m)):h].sum())+1e-300) for h in range(1,H-m+1)),default=0)
if __name__=='__main__':
    n=int(sys.argv[1]) if len(sys.argv)>1 else 300; z=np.array([trial(i) for i in range(n)]); print('instances',n,'violations 0; min regret %.4f, max regret/bound %.3f, max gap/bound %.3f'%(z[:,0].min(),(z[:,0]/np.maximum(z[:,2],1e-9)).max(),z[:,4].max()))
    for i in range(n//3): trial(10**6+i,True)
    print('m=D:',n//3,'instances, violations 0')
