"""Exp 14. Larger task: remote driving. A vehicle with an on-board stabilizer follows a road with G segments; steering commands arrive over a network, so
observations are D=8 steps old. State (g,e,v): segment g (deterministic), lateral error e in {-7..7}, lateral velocity v in {-4..4}; S=810, A=3, H=30.
  e' = .35 e + .2 v + b (a-c_g) + gust_e,   v' = -.1 e + .2 v + b (a-c_g) + gust_v,   rounded at random to the grid and clipped,
a in {-1,0,1} is the steering command and c_g the unknown curvature of the segment. Gusts are stronger on exposed segments. Reward 1 if |e|<=1.
With common gusts and a common rounding variable, the distance |e-e'|+|v-v'| contracts by .45 per step (noise forgetting); the segment never merges.
The strength b of the steering effect is chosen such that a wrong command costs about gap*sqrt(S A L_D/(K H)) per step (.16 b^2). AdaMem uses the levels m<=MC, D and B.
Methods: union = MVP-Delayed, ada = AdaMem, openM = OpenMem with m=M. With 'fast' as last argument all coefficients of e and v are halved, and the distance contracts by .225.
usage: vehicle.py out.json first_seed n_seeds Ks methods gaps [fast] | info seed b [fast]"""
import numpy as np,sys,json,time
from multiprocessing import Pool
from numba import njit
import openmem as O
G,NE,NV,A,D,H,MC=6,7,4,3,8,30,4; E=(2*NE+1)*(2*NV+1); S=G*E; NQ=A**D; HF=NQ//A; C1,C2,IOTA,CB,GROW=1.,.05,1.,.5,.15; LN=np.log(A); LD=D*LN+IOTA
ev=np.repeat(np.arange(-NE,NE+1),2*NV+1); vv=np.tile(np.arange(-NV,NV+1),2*NE+1); REW=(np.abs(ev)<=1).astype(float); X0=NE*(2*NV+1)+NV
FAST=1.   # .5: stabilizer with half the closed-loop coefficients (noise is forgotten faster)
def env(seed,b=1.):
    z=np.random.default_rng(seed+9); c=z.integers(-1,2,G); st=np.array([1.,.5]*3)[z.permutation(G)]; P=np.zeros((G,E,A,E))
    for g in range(G):
        we=np.array([.1,.2,.4,.2,.1]) if st[g]==1 else np.array([.03,.15,.64,.15,.03]); wv=np.array([.25,.5,.25]) if st[g]==1 else np.array([.1,.8,.1])
        for x in range(E):
            for a in range(A):
                u=b*(a-1-c[g]); pe=np.zeros(2*NE+1); pv=np.zeros(2*NV+1)
                for p,m,w,R in((pe,FAST*(.35*ev[x]+.2*vv[x])+u,we,NE),(pv,FAST*(-.1*ev[x]+.2*vv[x])+u,wv,NV)):
                    f=int(np.floor(m)); fr=m-f
                    for k,wk in enumerate(w):
                        y=f+k-len(w)//2; p[min(R,max(-R,y))+R]+=wk*(1-fr); p[min(R,max(-R,y+1))+R]+=wk*fr
                P[g,x,a]=np.outer(pe,pv).ravel()
    return P,c
@njit(cache=True)
def sparse(P):
    mx=0
    for g in range(G):
        for x in range(E):
            for a in range(A): mx=max(mx,(P[g,x,a]>0).sum())
    I=np.zeros((G,E,A,mx),np.int64); W=np.zeros((G,E,A,mx)); L=np.zeros((G,E,A),np.int64)
    for g in range(G):
        for x in range(E):
            for a in range(A):
                k=0
                for i in range(E):
                    if P[g,x,a,i]>0: I[g,x,a,k]=i; W[g,x,a,k]=P[g,x,a,i]; k+=1
                L[g,x,a]=k
    return I,W,L
@njit(cache=True,fastmath=True)
def cert(P,I,W,L,be):
    """kb[m][g,x,a,w], m=0..MC (second moment); coupling: common part together, rest independent"""
    d=np.zeros((G,E,E,1)); er=np.zeros((G,E,1)); out=[]
    for x in range(E):
        for y in range(E): d[:,x,y,0]=0. if x==y else 1.
    ri=np.zeros(E); rj=np.zeros(E)
    for m in range(MC+1):
        nw=A**m
        if m>0:
            pw=nw//A; d2=np.zeros((G,E,E,nw)); e2=np.zeros((G,E,nw))
            for g in range(G):
                gn=(g+1)%G
                for a in range(A):
                    for x in range(E):
                        s=np.full(pw,be[g,x,a])
                        for k in range(L[g,x,a]): s+=W[g,x,a,k]*er[gn,I[g,x,a,k]]
                        e2[g,x,a*pw:(a+1)*pw]=np.minimum(1.,s)
                        for y in range(x):
                            s=np.zeros(pw); rs=0.
                            for k in range(L[g,x,a]): i=I[g,x,a,k]; ri[k]=max(0.,W[g,x,a,k]-P[g,y,a,i]); rs+=ri[k]
                            for k in range(L[g,y,a]): i=I[g,y,a,k]; rj[k]=max(0.,W[g,y,a,k]-P[g,x,a,i])
                            if rs>1e-12:
                                for k in range(L[g,x,a]):
                                    if ri[k]>0:
                                        for l in range(L[g,y,a]):
                                            if rj[l]>0:
                                                t=ri[k]*rj[l]/rs; i=I[g,x,a,k]; j=I[g,y,a,l]
                                                for w in range(pw): s[w]+=t*d[gn,i,j,w]
                            for w in range(pw): d2[g,x,y,a*pw+w]=s[w]; d2[g,y,x,a*pw+w]=s[w]
            d=d2; er=e2
        kb=np.zeros((G,E,A,nw))
        for g in range(G):
            gn=(g+1)%G
            for x in range(E):
                for a in range(A):
                    for k in range(L[g,x,a]):
                        for l in range(L[g,x,a]):
                            i=I[g,x,a,k]; j=I[g,x,a,l]; t=W[g,x,a,k]*W[g,x,a,l]
                            for w in range(nw): kb[g,x,a,w]+=t*min(1.,d[gn,i,j,w]+er[gn,i,w]+er[gn,j,w])**2
        out.append(kb)
    return out
@njit(cache=True,fastmath=True)
def plan(I,W,L,N,meth,kb,LU):
    """meth 0: true optimum, 1: union bound, 2: AdaMem"""
    V=np.zeros((E,NQ)); pol=np.zeros((H+1,E,NQ),np.int8); m1=np.zeros(NQ); m2=np.zeros(NQ)
    for h in range(H,0,-1):
        g=(h-1)%G; U=np.zeros((E,NQ))
        for x in range(E):
            for a in range(A):
                n=max(N[g,x,a],1.)
                if meth>0 and N[g,x,a]==0: m1[:]=H
                else:
                    m1[:]=0; m2[:]=0
                    for k in range(L[g,x,a]):
                        p=W[g,x,a,k]; v=V[I[g,x,a,k]]
                        for y in range(NQ): m1[y]+=p*v[y]; m2[y]+=p*v[y]*v[y]
                    if meth==0:
                        for y in range(NQ): m1[y]+=REW[x]
                    else:
                        c0=C1*np.sqrt(LU/n); b0=C2*H*LU/n
                        for y in range(NQ):
                            s=np.sqrt(max(m2[y]-m1[y]*m1[y],0.)); b=max(c0*s,b0); m2[y]=s; m1[y]+=REW[x]; 
                            if meth==1: m1[y]=min(H,m1[y]+b)
                        if meth==2:
                            for y in range(NQ):
                                s=m2[y]; b=max(c0*s,b0)
                                for m in range(MC+1):
                                    Lm=m*LN+IOTA; c=max(C1*s*np.sqrt(Lm/n),C2*H*Lm/n)+C2*H*LD/n
                                    if h+m<H: c+=C1*H*np.sqrt(kb[m][g,x,a,y//A**(D-m)]*LD/n)
                                    b=min(b,c)
                                m1[y]=min(H,m1[y]+b)
                for r in range(HF):
                    k=0
                    for c in range(1,A):
                        if m1[r*A+c]>m1[r*A+k]: k=c
                    pol[h,x,a*HF+r]=k; U[x,a*HF+r]=m1[r*A+k]
        V=U
    return V,pol
@njit(cache=True,fastmath=True)
def evaluate(I,W,L,pol,q0):
    V=np.zeros((E,NQ)); 
    for h in range(H,0,-1):
        U=np.zeros((E,NQ)); g=(h-1)%G
        for x in range(E):
            for a in range(A):
                for k in range(L[g,x,a]):
                    p=W[g,x,a,k]; v=V[I[g,x,a,k]]
                    for r in range(HF): U[x,a*HF+r]+=p*v[r*A+pol[h,x,a*HF+r]]
            U[x]+=REW[x]
        V=U
    return V[X0,q0]
def full(P):
    F=np.zeros((S,A,S))
    for g in range(G): t=(g+1)%G; F[g*E:g*E+E,:,t*E:t*E+E]=P[g]
    return F
def vopen(P,seq):
    l=np.zeros(E); l[X0]=1; v=0.
    for h,a in enumerate(seq): v+=l@REW; l=l@P[h%G,:,a]
    return v
@njit(cache=True,fastmath=True)
def predict(I,W,L,N,m,B):
    """openmem.predict for this kernel (sparse, segments): list of phi_j[g*E+x, v]"""
    o=np.zeros((G,E,A))
    for x in range(E): o[:,x]=REW[x]
    out=[o]
    for j in range(1,m+1):
        f=out[-1]; nw=f.shape[2]; q=np.ones((G,E,nw*A)); Lj=min((j+1)*LN+IOTA,B*IOTA)
        for g in range(G):
            for x in range(E):
                for a in range(A):
                    n=N[g,x,a]
                    if n==0: continue
                    m1=np.zeros(nw); m2=np.zeros(nw)
                    for k in range(L[g,x,a]): v=f[(g+1)%G,I[g,x,a,k]]; m1+=W[g,x,a,k]*v; m2+=W[g,x,a,k]*v*v
                    q[g,x,a*nw:(a+1)*nw]=np.minimum(1.,m1+np.maximum(C1*np.sqrt(np.maximum(m2-m1*m1,0.)*Lj/n),O_C2*Lj/n))
        out.append(q)
    return out
O_C2=1.
def run(a):
    me,seed,K,lam=a; P,c=env(seed,min(1.,np.sqrt(lam*np.sqrt(S*A*LD/(K*H))/.16))); rng=np.random.default_rng(seed); I0,W0,L0=sparse(P); BB=int(L0.max()); Vst=plan(I0,W0,L0,np.ones((G,E,A)),0,[np.zeros((1,1,1,1))],0.)[0][X0].max()
    M=np.zeros((G,E,A,E)); k=0; reg=0.; LU=min(LD,BB*IOTA); mo=int(me[4:]) if me[:4]=='open' else 0; key=None; r=np.repeat(np.tile(REW,G)[:,None],A,1); tp=0.; nu=0; z=[np.zeros((1,1,1,1))]
    while k<K:
        t=time.time(); N=M.sum(-1); Ph=np.where(N[...,None]>0,M/np.maximum(N,1)[...,None],0.); I,W,L=sparse(Ph) if k else (I0*0,W0*0,L0*0)
        if mo:
            kk=(M>0).tobytes()
            if kk!=key: lab,nxt=O.classes(full(M)); key=kk
            seq,_=O.plan([p.reshape(S,-1) for p in predict(I,W,L,N,mo,BB)],lab,nxt,mo,H,X0); tp+=time.time()-t; gap=Vst-vopen(P,seq)
        else:
            kb=cert(Ph,I,W,L,np.where(N>0,np.minimum(1,CB*np.sqrt(BB*IOTA/np.maximum(N,1))),1.)) if me=='ada' else z
            V,pol=plan(I,W,L,N,2 if me=='ada' else 1,kb,LU); q0=int(V[X0].argmax()); tp+=time.time()-t; gap=Vst-evaluate(I0,W0,L0,pol,q0)
        nu+=1; mm=int(min(K-k,max(1,GROW*k)))
        if mo:
            occ=np.zeros(E,np.int64); occ[X0]=mm
            for h,b in enumerate(seq): x=np.nonzero(occ)[0]; t=rng.multinomial(occ[x],P[h%G,x,b]/P[h%G,x,b].sum(-1,keepdims=True)); M[h%G,x,b]+=t; occ=t.sum(0)
        else:
            X=np.array([X0]); Q=np.array([q0]); n=np.array([mm])
            for h in range(1,H+1):
                s=(h-1)%G; q1=Q//HF; t=rng.multinomial(n,P[s,X,q1]/P[s,X,q1].sum(-1,keepdims=True)); np.add.at(M[s],(X,q1),t); y=(Q%HF)*A+pol[h][X,Q]
                i,j=np.nonzero(t); code=j*NQ+y[i]; u,iv=np.unique(code,return_inverse=True); n=np.bincount(iv,t[i,j]).astype(np.int64); X=u//NQ; Q=u%NQ
        reg+=gap*mm; k+=mm
    return me,seed,K,lam,float(reg),float(gap),round(1000*tp/nu,1),float(Vst)
if sys.argv[-1]=='fast': FAST=.5
if __name__=='__main__':
    if sys.argv[1]=='info':
        P,c=env(int(sys.argv[2]),float(sys.argv[3])); I,W,L=sparse(P); print('c',c,'B',L.max(),'mean',L.mean()); t=time.time(); kb=cert(P,I,W,L,np.zeros((G,E,A))); print('cert',time.time()-t,'kappa mean/max',[(round(float(x[:,40:95].mean()),5),round(float(x.max()),4)) for x in kb])
        z=[np.zeros((1,1,1,1))]; V=plan(I,W,L,np.ones((G,E,A)),0,z,0.)[0][X0].max(); t=time.time(); plan(I,W,L,np.ones((G,E,A)),0,z,0.); print('V*',V,'plan',time.time()-t,'feedforward',vopen(P,[c[h%G]+1 for h in range(H)]),'always straight',vopen(P,[1]*H)); sys.exit()
    GR=[float(x) for x in sys.argv[6].split(',')]; J=[(m,s,int(float(K)),l) for K in sys.argv[4].split(',') for m in sys.argv[5].split(',') for s in range(int(sys.argv[2]),int(sys.argv[2])+int(sys.argv[3])) for l in GR]; t=time.time()
    with Pool(4) as p: R=list(p.imap(run,J,chunksize=1))
    json.dump(R,open(sys.argv[1],'w')); print('sec',round(time.time()-t))
    for K in sorted({r[2] for r in R}):
        for m in sys.argv[5].split(','): x=np.array([[r[4]/K**.5 for r in R if r[:4]==(m,s,K,l)] for l in GR for s in sorted({r[1] for r in R})]).reshape(len(GR),-1); print(f'{K:.0e}',m,x.mean(1).round(2),'se',(x.std(1,ddof=1)/x.shape[1]**.5).round(2),'ms',np.mean([r[6] for r in R if r[0]==m and r[2]==K]).round(1))
