"""Exp 12. OpenMem (Section 5.4): plan an action sequence with class-wise minima of optimistic m-step reward predictions. The time does not depend on D.
Same instances, gaps and seeds as separation_adaptive.py (m=1), random_mdp.py, tracking.py (m=D and other m), and the long-horizon runs of fastmem.py.
persistent: second task of fastmem_adaptive.py. usage: openmem.py out.json [c2] | test | time"""
import sys,json,time,numpy as np
from multiprocessing import Pool
C1,C2,IOTA=1.,1.,1.   # C2: rewards have range 1 here, so C2*1 equals C2*H=.05*20 of the other methods
def predict(P,r,N,m,B):
    """phi[j][x,v], v in A^(j+1): optimistic mean of the reward collected after j steps from x; the last action of v is the rewarded one"""
    S,A=r.shape; n=np.maximum(N,1.)[:,:,None]; out=[r.copy()]; PP=P.reshape(S*A,S)
    for j in range(1,m+1):
        f=out[-1]; L=min((j+1)*np.log(A)+IOTA,B*IOTA)   # A^(j+1) sequences v
        m1=(PP@f).reshape(S,A,-1); v=np.maximum((PP@(f*f)).reshape(S,A,-1)-m1*m1,0)
        m1=np.minimum(1,m1+np.maximum(C1*np.sqrt(v*L/n),C2*L/n)); m1[N==0]=1; out.append(m1.reshape(S,-1))
    return out
def classes(M):
    """empirical classes: finest partition in which all observed successors of a (block, action) lie in one block. returns labels and the block map (-1: no data)"""
    S,A=M.shape[:2]; lab=np.arange(S); X=[]; ch=True; xs,as_,ys=np.nonzero(M)
    if len(xs): X=[(xs[i[0]],as_[i[0]],ys[i]) for i in np.split(np.arange(len(xs)),np.nonzero(np.diff(xs*A+as_))[0]+1)]
    while ch:
        ch=False; tgt={}
        for x,a,ys in X:
            for y in ys:
                k=(lab[x],a); t=lab[tgt.setdefault(k,y)]
                if lab[y]!=t: lab[lab==lab[y]]=t; ch=True
    nxt=-np.ones((S,A),int)
    for x,a,ys in X: nxt[lab[x],a]=lab[ys[0]]
    return lab,nxt
def plan(phi,lab,nxt,m,H,x0,top=1.):
    """action sequence that maximizes the optimistic open-loop value, and this value"""
    u,lab=np.unique(lab,return_inverse=True); S=len(u); A=phi[0].shape[1]; W=A**m; G=np.full((S+1,W*A),top); w=np.arange(W); w1=w//(W//A)   # row S: unknown block
    for b in range(S): G[b]=phi[m][lab==b].min(0)
    nx=np.full((S+1,A),S); nx[:S]=np.where(nxt[u]>=0,np.searchsorted(u,nxt[u]),S); V=np.zeros((S+1,W)); pol=[]; ws=(w[:,None]*A+np.arange(A)); sh=ws%W; NX=nx[:,w1]
    for h in range(H-m,0,-1): Q=G[:,ws]+V[NX[:,:,None],sh[None]]; pol.append(Q.argmax(-1)); V=Q.max(-1)
    pol=pol[::-1]; tot=V[lab[x0]].copy()
    for t in range(m): tot+=phi[t][x0][w//A**(m-1-t)]
    q=int(tot.argmax()); val=float(tot[q]); seq=[(q//A**(m-1-i))%A for i in range(m)]; b=lab[x0]
    for h in range(H-m): a=int(pol[h][b,q]); seq.append(a); b=nx[b,q//(W//A)]; q=(q*A+a)%W
    return seq,val
def value(P,r,seq,x0):
    l=np.zeros(len(r)); l[x0]=1; v=0.
    for a in seq: v+=l@r[:,a]; l=l@P[:,a]
    return v
def learn(P,r,x0,H,m,K,B,Vst,seed,grow):
    S,A=r.shape; rng=np.random.default_rng(seed); M=np.zeros((S,A,S)); k=0; reg=0.; key=None; Pc=P/P.sum(-1,keepdims=True)
    while k<K:
        N=M.sum(-1); Ph=np.where(N[...,None]>0,M/np.maximum(N,1)[...,None],1/S); kk=(M>0).tobytes()
        if kk!=key: lab,nxt=classes(M); key=kk
        seq,_=plan(predict(Ph,r,N,m,B),lab,nxt,m,H,x0); mm=int(min(K-k,max(1,grow*k))); reg+=mm*(Vst-value(P,r,seq,x0)); occ=np.zeros(S,np.int64); occ[x0]=mm
        for a in seq: x=np.nonzero(occ)[0]; t=rng.multinomial(occ[x],Pc[x,a]); M[x,a]+=t; occ=t.sum(0)
        k+=mm
    return float(reg)
def sep_env(g,seed):
    import separation_adaptive as Z
    p=np.full(Z.A,.5); p[np.random.default_rng(seed).integers(Z.A)]+=g; N=Z.N; S=2*N+2; P=np.zeros((S,Z.A,S)); r=np.zeros((S,Z.A)); r[1:N+1]=1
    for a in range(Z.A): P[0,a,1:N+1]=p[a]/N; P[0,a,N+1:2*N+1]=(1-p[a])/N; P[1:,a,S-1]=1
    return P,r,p.max()
def track_env(g,seed):
    import tracking as T
    Q=T.env(g,seed); G,E=T.G,T.E; P=np.zeros((G*E,2,G*E)); r=np.zeros((G*E,2))
    for s in range(G):
        for e in range(E): t=(s+1)%G; P[s*E+e,:,t*E:t*E+E]=Q[s,e]; r[s*E+e]=T.REW[e]
    return P,r,Q
def run(a):
    task,K,m,lam,seed=a
    if task=='separation':
        import separation_adaptive as Z
        P,r,V=sep_env(lam*np.sqrt(Z.A*Z.LD/K),seed); reg=learn(P,r,0,Z.H,m,K,2*Z.N,V,seed,1/60)
    elif task=='random':
        import random_mdp as Z
        P,r=Z.env(.1,min(.9,lam*np.sqrt(Z.S*Z.A*Z.LD/(K*Z.H))),seed); reg=learn(P,r,0,Z.H,m,K,Z.S,Z.plan(P,r)[0][0].max(),seed,Z.GROW)
    elif task=='persistent':
        import fastmem_adaptive as F
        Q,RW,e,D,H=F.persistent_env(min(.4,lam*np.sqrt(20*(8*F.LN+F.IOTA)/(K*20))),seed); G,E=Q.shape[:2]; P=np.zeros((G*E,2,G*E))
        for g in range(G):
            t=(g+1)%G; P[g*E:g*E+E,:,t*E:t*E+E]=Q[g]
        reg=learn(P,RW.reshape(G*E,2),e,H,m,K,E,F.dp(Q,RW,np.zeros((G,E,2)),D,H,False)[0][1,e].max(),seed,F.GROW)
    else:
        import tracking as T, fastmem as F
        H=T.H if task=='tracking' else F.HL; P,r,Q=track_env(min(.9,lam*np.sqrt(T.G*T.E*2*T.LD/(K*H))),seed)
        V=T.plan(Q,np.zeros((T.G,T.E,2)),0,T.KB0,0.,T.TT)[0][T.R].max() if task=='tracking' else F.dp(Q,np.zeros((T.G,T.E,2)),F.MR,H,False)[0][1,T.R].max()
        reg=learn(P,r,T.R,H,m,K,T.E,V,seed,T.GROW)
    return task,K,m,lam,seed,reg
G5=(.125,.25,.5,1.,2.)
if __name__=='__main__':
    t=time.time(); jobs=[('separation',10**k,1,l,s) for k in (7,8,9) for l in (.1,.2,.4,.8) for s in range(100)]+[('random',10**k,8,l,s) for k in (7,8,9) for l in G5 for s in range(100,130)]
    jobs+=[('tracking',10**k,10,l,s) for k in (7,8,9) for l in G5 for s in range(200,230)]+[('tracking',10**9,m,l,s) for m in (1,2,3,4,6) for l in G5 for s in range(200,230)]+[('long',10**9,m,l,s) for m in (3,6) for l in G5 for s in range(200,220)]+[('persistent',10**k,m,l,s) for k in (5,6,7) for m in (2,4,8) for l in G5 for s in range(200,230)]
    if len(sys.argv)>2 and sys.argv[2]=='c2': C2=.05; sys.argv.pop(2); jobs=[a for a in jobs if a[1]==10**9 and a[:3:2] in (('separation',1),('random',8),('tracking',10))]   # smaller constant, K=1e9
    # an optional second argument i/n runs only every n-th job
    if len(sys.argv)>2: i,n=map(int,sys.argv[2].split('/')); jobs=jobs[i::n]
    if sys.argv[1]=='time':   # milliseconds per policy update, tracking kernels, H=100
        P,r,_=track_env(.05,200); N=np.full(r.shape,1e6); o={}
        for m in (3,6,10):
            v=[]
            for _ in range(4): t=time.perf_counter(); lab,nxt=classes(P); plan(predict(P,r,N,m,5),lab,nxt,m,100,0); v.append(time.perf_counter()-t)
            o[m]=round(1000*min(v),2)
        print(o); sys.exit()
    if sys.argv[1]=='test':
        for a in (jobs[1100],jobs[1640],jobs[2090],jobs[2700],jobs[2900],jobs[-1]): t=time.time(); print(a,run(a)[-1]/a[1]**.5,round(time.time()-t,2),flush=True)
        sys.exit()
    with Pool(4) as p: json.dump(list(p.imap(run,jobs,chunksize=2)),open(sys.argv[1],'w'))
    print('sec',round(time.time()-t))
