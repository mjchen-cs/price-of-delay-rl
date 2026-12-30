"""Exp 11. FastMem that chooses the short delay m from data (doubling rule of Appendix G.5).
After each batch of episodes, the planning loss g_h = V_h(s_h,w_h) - Q_h(s_h,w_h,a_{h+m}) is computed from the observed trajectories. If the loss
accumulated with the current m exceeds the bonuses accumulated so far, m is doubled (1,2,4,...,D). No parameter of the forgetting is given.
tracking  : instances, gaps and seeds of tracking.py (noise forgotten quickly, small m suffices)
persistent: a disturbance x is drawn every L=5 steps and stays until the next draw, so m >= L-1 = 4 is needed.
usage: fastmem_adaptive.py out.json"""
import sys,json,time,numpy as np
from multiprocessing import Pool
from numba import njit
import tracking as T
C1,C2,IOTA,GROW=T.C1,T.C2,T.IOTA,T.GROW; A=2; LN=np.log(A)
@njit(cache=True)
def dp(P,RW,N,m,H,bonus):
    """delay-m dynamic program: values V[h,x,w], Q[h,x,w,c] and bonuses b[h,x,w,c]"""
    G,E=P.shape[:2]; nq=A**m; hf=nq//A; V=np.zeros((H+2,E,nq)); Q=np.zeros((H+2,E,nq,A)); bo=np.zeros((H+2,E,nq,A)); UB=E*IOTA
    for h in range(H,0,-1):
        g=(h-1)%G; L=min(min(m,H-h)*LN+IOTA,UB)
        for x in range(E):
            for q in range(nq):
                a=q//hf; n=max(N[g,x,a],1.); r0=(q%hf)*A; best=-1.
                for c in range(A):
                    if bonus and N[g,x,a]==0: Q[h,x,q,c]=H; bo[h,x,q,c]=H; best=max(best,H); continue
                    m1=0.; m2=0.
                    for i in range(E): v=V[h+1,i,r0+c]; m1+=P[g,x,a,i]*v; m2+=P[g,x,a,i]*v*v
                    z=RW[g,x,a]+m1
                    if bonus:
                        b=max(C1*np.sqrt(max(m2-m1*m1,0.)*L/n),C2*H*L/n); bo[h,x,q,c]=b; z=min(H,z+b)
                    Q[h,x,q,c]=z; best=max(best,z)
                V[h,x,q]=best
    return V,Q,bo
@njit(cache=True)
def policy(Ph,Q,m,D,H):
    """pr[h,x,q,c]: law of the action appended at (s_h,q_h) with delay D"""
    G,E=Ph.shape[:2]; NQ=A**D; J=D-m; nj=A**J; nw=A**m; pr=np.zeros((H+1,E,NQ,A))
    for h in range(1,H+1):
        if h+D>H: pr[h,:,:,0]=1.; continue
        for x in range(E):
            for u in range(nj):
                l=np.zeros(E); l[x]=1.
                for i in range(J):
                    a=(u//A**(J-1-i))%A; l2=np.zeros(E)
                    for z in range(E):
                        if l[z]>0:
                            for y in range(E): l2[y]+=l[z]*Ph[(h-1+i)%G,z,a,y]
                    l=l2
                for w in range(nw):
                    for z in range(E): pr[h,x,u*nw+w,1 if Q[h+J,z,w,1]>Q[h+J,z,w,0] else 0]+=l[z]
    return pr
def first_queue(Ph,Q,w1,m,D,x0):
    G,E=Ph.shape[:2]; law={w1:1.}
    for j in range(D-m):
        nw={}
        for q,p in law.items():
            l=np.zeros(E); l[x0]=1
            for i in range(j): l=l@Ph[i%G,:,(q//A**(m+j-1-i))%A]
            w=q%A**m; c1=l[Q[1+j,:,w,1]>Q[1+j,:,w,0]].sum()
            for a,c in ((0,l.sum()-c1),(1,c1)):
                if c>1e-15: nw[q*A+a]=nw.get(q*A+a,0)+p*c
        law=nw
    v=np.zeros(A**D)
    for q,p in law.items(): v[q]=p
    return v/v.sum()
@njit(cache=True)
def evaluate(P,RW,pr,D,H):
    G,E=P.shape[:2]; NQ=A**D; V=np.zeros((E,NQ)); hf=NQ//A
    for h in range(H,0,-1):
        W=np.zeros((E,NQ)); g=(h-1)%G
        for x in range(E):
            for q in range(NQ):
                a=q//hf; s=RW[g,x,a]
                for c in range(A):
                    if pr[h,x,q,c]>0:
                        y=(q%hf)*A+c
                        for i in range(E): s+=pr[h,x,q,c]*P[g,x,a,i]*V[i,y]
                W[x,q]=s
        V=W
    return V
def tracking_env(gap,seed):
    P=T.env(gap,seed); RW=np.zeros(P.shape[:3]); RW[:]=T.REW[None,:,None]; return P,RW,T.R,T.D,T.H
def persistent_env(gap,seed,L=5):
    """state (phase,x), x in {0,1}. phases 0..L-2: x stays, reward 1 if a=x. phase L-1: x is redrawn, P(x=1)=.3 for the better action, .3+gap otherwise"""
    b=int(np.random.default_rng(seed+9).integers(2)); P=np.zeros((L,2,2,2)); RW=np.zeros((L,2,2))
    for g in range(L-1):
        for x in range(2): P[g,x,:,x]=1; RW[g,x,x]=1
    for a in range(2): p=.3+(0 if a==b else gap); P[L-1,:,a]=[1-p,p]
    return P,RW,0,8,20
def run(a):
    task,K,m,lam,seed=a; ada=m==0
    if task=='tracking': P,RW,x0,D,H=tracking_env(min(.9,lam*np.sqrt(T.G*T.E*A*T.LD/(K*T.H))),seed)
    else: P,RW,x0,D,H=persistent_env(min(.4,lam*np.sqrt(10*A*(8*LN+IOTA)/(K*20))),seed)
    G,E=P.shape[:2]; NQ=A**D; hf=NQ//A; rng=np.random.default_rng(seed); N=np.zeros((G,E,A)); M=np.zeros((G,E,A,E))
    Vst=dp(P,RW,N,D,H,False)[0][1,x0].max(); k=0; reg=0.; loss=0.; bon=0.; path=[]
    if ada: m=1
    while k<K:
        Ph=np.where(N[...,None]>0,M/np.maximum(N,1)[...,None],1/E); V,Q,bo=dp(Ph,RW,N,m,H,True); w1=int(V[1,x0].argmax())
        if m<D: q0=first_queue(Ph,Q,w1,m,D,x0)
        else: q0=np.eye(NQ)[w1]
        pr=policy(Ph,Q,m,D,H); gap=Vst-q0@evaluate(P,RW,pr,D,H)[x0]; mm=int(min(K-k,max(1,GROW*k)))
        occ=np.zeros((E,NQ),np.int64); occ[x0]=rng.multinomial(mm,q0)
        for h in range(1,H+1):
            x,q=np.nonzero(occ); s=(h-1)%G; q1=q//hf; n=occ[x,q]; w=q//A**(D-m); n1=rng.binomial(n,np.clip(pr[h][x,q,1],0,1)); occ=np.zeros((E,NQ),np.int64)
            for c,nn in ((0,n-n1),(1,n1)):
                nxt=(q//A**(D-m-1))%A if m<D else c      # the action a_{h+m}
                if h+m<=H: loss+=float((nn*(V[h][x,w]-Q[h][x,w,nxt])).sum())
                bon+=float((nn*bo[h][x,w,nxt]).sum())
                t=rng.multinomial(nn,P[s,x,q1]/P[s,x,q1].sum(-1,keepdims=True)); np.add.at(M[s],(x,q1),t); np.add.at(occ.T,(q%hf)*A+c,t)
        N=M.sum(-1); reg+=gap*mm; k+=mm
        if ada and m<D and loss>bon: path.append([m,k]); m=min(2*m,D); loss=0.
    return task,K,0 if ada else m,lam,seed,float(reg),m,path
if __name__=='__main__':
    t=time.time(); GP=(.125,.25,.5,1.,2.)
    jobs=[('tracking',10**9,0,l,s) for l in GP for s in range(200,230)]+[('persistent',K,m,l,s) for K in (10**5,10**6,10**7) for m in (0,1,2,4) for l in GP for s in range(200,230)]
    if sys.argv[1]=='test':
        for a in (('tracking',10**9,3,1.,200),('tracking',10**9,0,1.,200),('persistent',10**6,0,1.,200),('persistent',10**6,1,1.,200),('persistent',10**6,2,1.,200),('persistent',10**6,4,1.,200)):
            t=time.time(); r=run(a); print(a,round(r[5]/a[1]**.5,3),r[6:],round(time.time()-t,1),flush=True)
        sys.exit()
    with Pool(4) as p: json.dump(p.map(run,jobs,chunksize=1),open(sys.argv[1],'w'))
    print('sec',round(time.time()-t))
