"""Exp 10. FastMem on the tracking task: plan for the short delay m, act on a state sampled from the estimated model.
exact: D=10, H=20 (same instances and seeds as tracking.py), policy evaluated exactly.
long : D up to 80, H=100. Regret is measured against the optimal value for delay MR=8, which is at least that for delay D (conservative).
       Visits are simulated with NP paths per policy and scaled to the number of episodes; the regret is the mean of exact advantages along the paths.
usage: fastmem.py exact|long|time out.json"""
import sys,json,time,numpy as np
from multiprocessing import Pool
from numba import njit
import tracking as T
from tracking import G,R,E,A,C1,C2,IOTA,CB,LN,REW,env,GROW
@njit(cache=True)
def dp(P,N,m,H,bonus):
    """delay-m dynamic program. Q[h,x,w,c], V[h,x,w]"""
    nq=A**m; hf=nq//A; V=np.zeros((H+2,E,nq)); Q=np.zeros((H+2,E,nq,A)); UB=E*IOTA
    for h in range(H,0,-1):
        g=(h-1)%G; L=min(min(m,H-h)*LN+IOTA,UB)
        for x in range(E):
            for q in range(nq):
                a=q//hf; n=max(N[g,x,a],1.); r0=(q%hf)*A; b=-1.
                for c in range(A):
                    if bonus and N[g,x,a]==0: Q[h,x,q,c]=H; b=max(b,H); continue
                    m1=0.; m2=0.
                    for i in range(E): v=V[h+1,i,r0+c]; m1+=P[g,x,a,i]*v; m2+=P[g,x,a,i]*v*v
                    z=REW[x]+m1
                    if bonus: z=min(H,z+max(C1*np.sqrt(max(m2-m1*m1,0.)*L/n),C2*H*L/n))
                    Q[h,x,q,c]=z; b=max(b,z)
                V[h,x,q]=b
    return V,Q
@njit(cache=True)
def greedy(Q):
    o=np.zeros(Q.shape[:3],np.int64)
    for h in range(Q.shape[0]):
        for x in range(Q.shape[1]):
            for q in range(Q.shape[2]):
                k=0
                for c in range(1,A):
                    if Q[h,x,q,c]>Q[h,x,q,k]: k=c
                o[h,x,q]=k
    return o
@njit(cache=True)
def full_policy(Ph,pol,m,D,H):
    """pr[h,x,q,c]: law of the action appended at (s_h,q_h) with delay D"""
    NQ=A**D; J=D-m; nj=A**J; nw=A**m; pr=np.zeros((H+1,E,NQ,A))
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
                    for z in range(E): pr[h,x,u*nw+w,pol[h+J,z,w]]+=l[z]
    return pr
def first_queue(Ph,pol,w1,m,D):
    """law of the first queue: a_1..a_m = w1, then sampled states started at s_1"""
    law={w1:1.}
    for j in range(D-m):
        nw={}
        for q,p in law.items():
            l=np.zeros(E); l[R]=1
            for i in range(j): l=l@Ph[i%G,:,(q//A**(m+j-1-i))%A]
            c=np.bincount(pol[1+j,:,q%A**m],weights=l,minlength=A)
            for a in range(A):
                if c[a]>1e-15: nw[q*A+a]=nw.get(q*A+a,0)+p*c[a]
        law=nw
    v=np.zeros(A**D)
    for q,p in law.items(): v[q]=p
    return v/v.sum()
@njit(cache=True)
def evaluate(P,pr,D,H):
    NQ=A**D; V=np.zeros((E,NQ)); hf=NQ//A
    for h in range(H,0,-1):
        W=np.zeros((E,NQ)); g=(h-1)%G
        for x in range(E):
            for q in range(NQ):
                a=q//hf; s=REW[x]
                for c in range(A):
                    if pr[h,x,q,c]>0:
                        y=(q%hf)*A+c
                        for i in range(E): s+=pr[h,x,q,c]*P[g,x,a,i]*V[i,y]
                W[x,q]=s
        V=W
    return V[R]
def run_exact(a):
    K,m,lam,seed=a; D,H=T.D,T.H; NQ=A**D; g=min(.9,lam*np.sqrt(G*E*A*T.LD/(K*H))); P=env(g,seed); rng=np.random.default_rng(seed)
    N=np.zeros((G,E,A)); M=np.zeros((G,E,A,E)); Vst=T.plan(P,N,0,T.KB0,0.,T.TT)[0][R].max(); k=0; reg=0.
    while k<K:
        Ph=np.where(N[...,None]>0,M/np.maximum(N,1)[...,None],1/E); V,Q=dp(Ph,N,m,H,True); pol=greedy(Q); w1=int(V[1,R].argmax())
        q0=first_queue(Ph,pol,w1,m,D); pr=full_policy(Ph,pol,m,D,H); gap=Vst-q0@evaluate(P,pr,D,H); mm=int(min(K-k,max(1,GROW*k)))
        occ=np.zeros((E,NQ),np.int64); occ[R]=rng.multinomial(mm,q0)
        for h in range(1,H+1):
            x,q=np.nonzero(occ); s=(h-1)%G; q1=q//(NQ//A); n=occ[x,q]; p1=np.clip(pr[h][x,q,1],0,1); n1=rng.binomial(n,p1); occ=np.zeros((E,NQ),np.int64)
            for c,nn in ((0,n-n1),(1,n1)):
                t=rng.multinomial(nn,P[s,x,q1]/P[s,x,q1].sum(-1,keepdims=True)); np.add.at(M[s],(x,q1),t); np.add.at(occ.T,(q%(NQ//A))*A+c,t)
        N=M.sum(-1); reg+=gap*mm; k+=mm
    return K,m,lam,seed,float(reg)
@njit(cache=True)
def rollout(P,Ph,pol,w1,VR,QR,m,mr,D,H,NP,seed):
    """NP episodes with delay D. returns mean regret against delay mr (sum of advantages) and visit counts per (segment,x,a)"""
    np.random.seed(seed); C=np.zeros((G,E,A)); tot=0.; best=VR[1,R].max(); cP=np.zeros(P.shape); cH=np.zeros(P.shape)
    for g in range(G):
        for x in range(E):
            for a in range(A): cP[g,x,a]=np.cumsum(P[g,x,a]); cH[g,x,a]=np.cumsum(Ph[g,x,a])
    for e in range(NP):
        ac=np.zeros(H+m+1,np.int64); s=np.zeros(H+2,np.int64); s[1]=R; v=w1
        for i in range(m,0,-1): ac[i]=v%A; v//=A
        # virtual time h: decide a_{h+m} from s_{max(1,h-(D-m))}; the real states up to that time are already generated
        for h in range(1,H+1):
            if h+m<=H:
                o=max(1,h-(D-m)); z=s[o]
                for t in range(o,h):
                    z=min(E-1,np.searchsorted(cH[(t-1)%G,z,ac[t]],np.random.random(),side='right'))
                w=0
                for i in range(m): w=w*A+ac[h+i]
                ac[h+m]=pol[h,z,w]
            s[h+1]=min(E-1,np.searchsorted(cP[(h-1)%G,s[h],ac[h]],np.random.random(),side='right'))
            C[(h-1)%G,s[h],ac[h]]+=1
        w=0
        for i in range(mr): w=w*A+ac[1+i]
        tot+=best-VR[1,R,w]
        for h in range(1,H-mr+1):
            w=0
            for i in range(mr): w=w*A+ac[h+i]
            tot+=VR[h,s[h],w]-QR[h,s[h],w,ac[h+mr]]
    return tot/NP,C/NP
MR,HL,NP=8,100,1000
def run_long(a):
    K,D,m,lam,seed=a; H=HL; g=min(.9,lam*np.sqrt(G*E*A*(10*LN+IOTA)/(K*H))); P=env(g,seed); rng=np.random.default_rng(seed)
    N=np.zeros((G,E,A)); M=np.zeros((G,E,A,E)); VR,QR=dp(P,N,MR,H,False); k=0; reg=0.; j=0
    while k<K:
        Ph=np.where(N[...,None]>0,M/np.maximum(N,1)[...,None],1/E); V,Q=dp(Ph,N,m,H,True); pol=greedy(Q); mm=int(min(K-k,max(1,GROW*k)))
        n=min(NP,mm); gap,C=rollout(P,Ph,pol,int(V[1,R].argmax()),VR,QR,m,MR,D,H,n,seed*1000+j); j+=1
        cnt=np.rint(C*mm).astype(np.int64); M+=rng.multinomial(cnt,P/P.sum(-1,keepdims=True)); N=M.sum(-1); reg+=gap*mm; k+=mm
    return K,D,m,lam,seed,float(reg)
if __name__=='__main__':
    mode,out=sys.argv[1:3]; GP=(.125,.25,.5,1.,2.); t=time.time()
    if mode=='exact': f,jobs=run_exact,[(K,m,l,s) for K,m in [(10**k,3) for k in (9,8,7,6,5)]+[(10**9,m) for m in (1,2,4,6)] for l in GP for s in range(200,230)]
    if mode=='long': f,jobs=run_long,[(10**9,D,3,l,s) for D in (80,40,20,10) for l in GP for s in range(200,220)]
    if mode=='test':
        for a in ((10**9,3,1.,200),(10**9,3,1.,201)): t=time.time(); print(run_exact(a)[-1]/a[0]**.5,time.time()-t)
        for a in ((10**9,80,3,1.,200),(10**9,10,3,1.,200)): t=time.time(); print(run_long(a)[-1]/a[0]**.5,time.time()-t)
        sys.exit()
    with Pool(4) as p: json.dump(p.map(f,jobs,chunksize=1),open(out,'w'))
    print('sec',round(time.time()-t))
