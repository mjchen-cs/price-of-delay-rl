"""Exp 5. Remote tracking with a reference trajectory. State (g,e): the reference segment g moves deterministically (never merges, so uniform
forgetting fails with coefficient 1); the tracking error follows e' = clip(floor(RHO*e+U)+w), so it contracts at rate RHO in |e-e'| (noise forgetting, Delta=2R).
The action selects one of two controller modes; the matching mode of a segment makes small disturbances w more likely.
Methods: union = MVP-Delayed bonus, ada2 = AdaMem, trunc = TruncMem (knows RHO, Delta).
Step h only reaches segment (h-1)%G, so only these states are planned; this does not change any policy.
usage: tracking.py out.json first_seed n_seeds gaps Ks"""
import numpy as np, sys, json, time
from multiprocessing import Pool
from numba import njit
G,R,A,D,H,RHO=4,4,2,10,20,.2; E=2*R+1; S=G*E; C1,C2,IOTA,CB=1.,.05,1.,.5; LN=np.log(A); LD=D*LN+IOTA; NQ=A**D; GROW=.15
Lm=np.array([m*LN+IOTA for m in range(D+1)]); ev=np.arange(-R,R+1); REW=(np.abs(ev)<=1).astype(float)
def env(g,seed):
    """P[g,e,a,e'] error kernel in segment g"""
    z=np.random.default_rng(seed+9); best=z.integers(A,size=G); P=np.zeros((G,E,A,E))
    for s in range(G):
        for a in range(A):
            t=g if a==best[s] else -g; w=np.where(np.abs(ev)<=1,1+t,1-t/2)/E
            for i,e in enumerate(ev):
                x=RHO*e; f=int(np.floor(x)); fr=x-f
                for k,wk in zip(ev,w):
                    P[s,i,a,min(R,max(-R,f+k))+R]+=wk*(1-fr); P[s,i,a,min(R,max(-R,f+1+k))+R]+=wk*fr
    return P
@njit(cache=True)
def cert(P,be,square):
    """kb[m,g,e,a,w]: certificate for a transition taken in segment g. Coupling distance: smaller of the overlap+independent and the monotone coupling."""
    kb=np.zeros((D,G,E,A,NQ//A)); d=np.zeros((G,E,E,1)); er=np.zeros((G,E,1))
    for x in range(E):
        for y in range(E): d[:,x,y,0]=0. if x==y else 1.
    ga=np.zeros((2,G,A,E,E,E,E))
    for g in range(G):
        for a in range(A):
            for x in range(E):
                for y in range(E):
                    p=P[g,x,a]; q=P[g,y,a]; mn=np.minimum(p,q); rs=1-mn.sum()
                    for i in range(E):
                        ga[0,g,a,x,y,i,i]+=mn[i]
                        if rs>1e-13:
                            for j in range(E): ga[0,g,a,x,y,i,j]+=(p[i]-mn[i])*(q[j]-mn[j])/rs
                    i=j=0; u=p[0]; v=q[0]
                    while i<E and j<E:
                        t=min(u,v); ga[1,g,a,x,y,i,j]+=t; u-=t; v-=t
                        if u<=v:
                            i+=1
                            if i<E: u=p[i]
                        else:
                            j+=1
                            if j<E: v=q[j]
    for m in range(D):
        nw=A**m
        if m>0:
            d2=np.zeros((G,E,E,nw)); e2=np.zeros((G,E,nw)); pw=nw//A
            for g in range(G):
                gn=(g+1)%G
                for a in range(A):
                    for w in range(pw):
                        for x in range(E):
                            s=be[g,x,a]
                            for i in range(E): s+=P[g,x,a,i]*er[gn,i,w]
                            e2[g,x,a*pw+w]=min(1.,s)
                            for y in range(E):
                                if x==y: continue
                                b=1.
                                for c in range(2):
                                    s=0.
                                    for i in range(E):
                                        for j in range(E): s+=ga[c,g,a,x,y,i,j]*d[gn,i,j,w]
                                    b=min(b,s)
                                d2[g,x,y,a*pw+w]=b
            d=d2; er=e2
        for g in range(G):
            gn=(g+1)%G
            for w in range(nw):
                T=np.zeros((E,E))
                for i in range(E):
                    for j in range(E): T[i,j]=min(1.,d[gn,i,j,w]+er[gn,i,w]+er[gn,j,w])**2
                for x in range(E):
                    for a in range(A):
                        s=0.
                        for i in range(E):
                            for j in range(E): s+=P[g,x,a,i]*P[g,x,a,j]*T[i,j]
                        kb[m,g,x,a,w]=min(1.,s)
    return kb
@njit(cache=True)
def plan(P,N,meth,kb,LU,tt):
    """meth 0: no bonus (true optimum), 1 union, 2 AdaMem, 3 TruncMem"""
    V=np.zeros((E,NQ)); pol=np.zeros((H+1,E,NQ),np.int64); half=NQ//A; used=0.; tot=0.
    for h in range(H,0,-1):
        g=(h-1)%G; Q=np.zeros((E,A,NQ))
        for x in range(E):
            for a in range(A):
                n=max(N[g,x,a],1.); p=P[g,x,a]
                for y in range(NQ):
                    if meth>0 and N[g,x,a]==0: Q[x,a,y]=H; continue
                    m1=0.; m2=0.
                    for i in range(E): m1+=p[i]*V[i,y]; m2+=p[i]*V[i,y]**2
                    b=0.
                    if meth>0:
                        v=max(m2-m1*m1,0.); b=max(C1*np.sqrt(v*LU/n),C2*H*LU/n); b0=b
                        if meth>1:
                            for m in range(D):
                                c=max(C1*np.sqrt(v*Lm[m]/n),C2*H*Lm[m]/n)+C2*H*LD/n
                                if c>=b: continue
                                if h+m<H: c+=C1*np.sqrt(LD/n)*(H*np.sqrt(kb[m,g,x,a,y//A**(D-m)]) if meth==2 else tt[m])
                                if c<b: b=c
                        if h<=H-D: tot+=1; used+=b<b0*(1-1e-9)
                    Q[x,a,y]=min(H,m1+b+REW[x])
        for x in range(E):
            for a in range(A):
                for r in range(half):
                    k=0
                    for c in range(1,A):
                        if Q[x,a,r*A+c]>Q[x,a,r*A+k]: k=c
                    pol[h,x,a*half+r]=k; V[x,a*half+r]=Q[x,a,r*A+k]
    return V,pol,used/max(tot,1)
@njit(cache=True)
def evaluate(P,pol,q0):
    V=np.zeros((E,NQ)); half=NQ//A
    for h in range(H,0,-1):
        W=np.zeros((E,NQ)); g=(h-1)%G
        for x in range(E):
            for q in range(NQ):
                a=q//half; y=(q%half)*A+pol[h,x,q]; s=REW[x]
                for i in range(E): s+=P[g,x,a,i]*V[i,y]
                W[x,q]=s
        V=W
    return V[R,q0]
TT=np.array([min(H,2*R*RHO**m/(1-RHO)) for m in range(D)]); KB0=np.zeros((1,1,1,1,1))
def run(a):
    K,me,lam,seed=a; g=min(.9,lam*np.sqrt(G*E*A*LD/(K*H))); P=env(g,seed); rng=np.random.default_rng(seed); code={'union':1,'ada2':2,'trunc':3}[me]
    N=np.zeros((G,E,A)); M=np.zeros((G,E,A,E)); Vst=plan(P,N,0,KB0,0.,TT)[0][R].max(); k=0; reg=0.; LU=min(LD,E*IOTA); us=0
    while k<K:
        Ph=np.where(N[...,None]>0,M/np.maximum(N,1)[...,None],1/E)
        kb=cert(Ph,np.where(N>0,np.minimum(1,CB*np.sqrt(E*IOTA/np.maximum(N,1))),1.),True) if code==2 else KB0
        V,pol,us=plan(Ph,N,code,kb,LU,TT); q0=int(V[R].argmax()); gap=Vst-evaluate(P,pol,q0); m=int(min(K-k,max(1,GROW*k)))
        occ=np.zeros((E,NQ),np.int64); occ[R,q0]=m
        for h in range(1,H+1):
            x,q=np.nonzero(occ); s=(h-1)%G; q1=q//(NQ//A); c=rng.multinomial(occ[x,q],P[s,x,q1]/P[s,x,q1].sum(-1,keepdims=True)); np.add.at(M[s],(x,q1),c)
            y=(q%(NQ//A))*A+pol[h][x,q]; occ=np.zeros((E,NQ),np.int64); np.add.at(occ.T,y,c)
        N=M.sum(-1); reg+=gap*m; k+=m
    return K,me,lam,seed,float(reg),float(us)
if __name__=="__main__":
    out,s0,ns=sys.argv[1],int(sys.argv[2]),int(sys.argv[3]); L=[float(x) for x in sys.argv[4].split(',')]; Ks=[int(float(x)) for x in sys.argv[5].split(',')]
    t=time.time(); jobs=[(K,m,l,s) for K in Ks[::-1] for m in('ada2','union','trunc') for l in L for s in range(s0,s0+ns)]
    with Pool(4) as p: res=p.map(run,jobs,chunksize=1)
    json.dump(res,open(out,'w')); print('sec',round(time.time()-t))
    for me in('union','ada2','trunc'):
        o=[]
        for K in Ks:
            g={}
            for x in res:
                if x[0]==K and x[1]==me: g.setdefault(x[2],[]).append((x[4]/K**.5,x[5]))
            l=max(g,key=lambda l:np.mean([z[0] for z in g[l]])); z=np.array(g[l])[:,0]; o.append(f"{z.mean():.2f}({z.std(ddof=1)/len(z)**.5:.2f}) g{l} {np.mean([y[1] for v in g.values() for y in v]):.2f}")
        print(me,o)
