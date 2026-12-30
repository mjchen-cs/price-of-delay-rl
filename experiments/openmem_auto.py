"""Exp 13. OpenMem without prior knowledge (Algorithm 4, Appendix H.5). In every policy update, q_l is the largest estimated probability that two chains
that start in one empirical block still differ after l steps. If q_l <= 1/2, then m_l = l*ceil(log(H^2 sqrt K)/log(1/q_l)) steps suffice. The smallest
m_l <= D is used in OpenMem; if there is none, one batch of AdaMem is played. Nothing about the forgetting is given.
Same instances, gaps and seeds as openmem.py; task persistent-ada is AdaMem alone on the task with persistent disturbances.
Constants (theory -> here): known if n >= 1024 l^2 B -> n >= C0 l^2 B; event bonus 8 m B/n -> C2 m B/n; the radii in q_l are omitted.
q_l uses the better of two explicit couplings instead of an optimal one, which can only make it larger.
usage: openmem_auto.py out.json [c2] | pilot out.json"""
import sys,json,time,numpy as np
from multiprocessing import Pool
from numba import njit
import openmem as O
C0,C2=16.,.05
@njit(cache=True)
def step(Ph,kn,lab,d,mono):
    """one step of the recursion for c_j: d[x,y,w] -> [x,y,(a,w)] for pairs in one block; unknown pairs stop the comparison (cost 0)"""
    S,A=kn.shape; W=d.shape[2]; o=np.zeros((S,S,A*W)); ga=np.zeros((S,S))
    for x in range(S):
        for y in range(x):
            if lab[x]!=lab[y]: continue
            for a in range(A):
                if not(kn[x,a] and kn[y,a]): continue
                p=Ph[x,a]; q=Ph[y,a]; mn=np.minimum(p,q); rs=1-mn.sum(); b=np.zeros(W)
                if rs>1e-13:
                    for i in range(S):
                        if p[i]>mn[i]:
                            for j in range(S):
                                if q[j]>mn[j]: b+=(p[i]-mn[i])*(q[j]-mn[j])/rs*d[i,j]
                if mono:
                    c=np.zeros(W); i=j=0; u=p[0]; v=q[0]
                    while i<S and j<S:
                        t=min(u,v)
                        if t>0 and i!=j: c+=t*d[i,j]
                        u-=t; v-=t
                        if u<=v:
                            i+=1
                            if i<S: u=p[i]
                        else:
                            j+=1
                            if j<S: v=q[j]
                    b=np.minimum(b,c)
                o[x,y,a*W:(a+1)*W]=b; o[y,x,a*W:(a+1)*W]=b
    return o
def memory(Ph,n,lab,B,H,K,D,mono):
    """(l,m) with the smallest m=m_l<=D, or (0,0). l is increased only while l < the best m found so far"""
    S=len(Ph); best=(0,D+1); l=1
    while l<best[1]:
        kn=n>=C0*l*l*B; d=(1.-np.eye(S))[:,:,None]
        for _ in range(l): d=step(Ph,kn,lab,d,mono)
        q=d.max()
        if q<=.5: m=l*(max(1,int(np.ceil(np.log(H*H*np.sqrt(K))/-np.log(q)-1e-9))) if q>0 else 1); best=min(best,(l,m),key=lambda z:z[1])
        l+=1
    return best if best[0] else (0,0)
def events(Ph,n,kn,m,B):
    """optimistic probabilities of an event in the first j+1 transitions, j=0..m"""
    S,A=n.shape; b=np.where(kn,np.minimum(1,C2*m*B/np.maximum(n,1)),1.); o=[b]
    for j in range(m): f=((1+1/m)*(Ph.reshape(S*A,S)@o[-1])).reshape(S,A,-1); f=np.minimum(1,f+b[:,:,None]); f[~kn]=1; o.append(f.reshape(S,-1))
    return o
def learn(P,r,x0,H,D,K,B,Vst,seed,grow,ada,mono=False,only_ada=False):
    S,A=r.shape; rng=np.random.default_rng(seed); M=np.zeros((S,A,S)); k=0; reg=0.; key=None; Pc=P/P.sum(-1,keepdims=True); use={}
    while k<K:
        n=M.sum(-1); Ph=np.where(n[...,None]>0,M/np.maximum(n,1)[...,None],1/S); kk=(M>0).tobytes(); mm=int(min(K-k,max(1,grow*k)))
        if kk!=key: lab,nxt=O.classes(M); key=kk
        l,m=(0,0) if only_ada else memory(Ph,n,lab,B,H,K,D,mono); use[m]=use.get(m,0)+mm
        if m==0: reg+=mm*(Vst-ada(M,mm,rng))      # one batch of AdaMem; adds its counts to M
        else:
            w=events(Ph,n,n>=C0*l*l*B,m,B); g=[p+(H+1)*q for p,q in zip(O.predict(Ph,r,n,m,B),w)]; seq,_=O.plan(g,lab,nxt,m,H,x0,0.)
            reg+=mm*(Vst-O.value(P,r,seq,x0)); occ=np.zeros(S,np.int64); occ[x0]=mm
            for a in seq: x=np.nonzero(occ)[0]; t=rng.multinomial(occ[x],Pc[x,a]); M[x,a]+=t; occ=t.sum(0)
        k+=mm
    return float(reg),m,{str(a):b/K for a,b in use.items()}
def ada_random(P,r,Z,x0=0):
    S,A,D,H,NQ=Z.S,Z.A,Z.D,Z.H,Z.NQ; Pc=P/P.sum(-1,keepdims=True)
    def f(M,mm,rng):
        N=M.sum(-1); Ph=np.where(N[:,:,None]>0,M/np.maximum(N,1)[:,:,None],1/S); n=np.maximum(N,1).reshape(-1,1); un=N.reshape(-1)==0
        tails=[Z.C1*H*np.sqrt(np.repeat(x.reshape(S*A,-1),NQ//x.shape[-1],1)*Z.LD/n)+Z.C2*H*Z.LD/n for x in Z.cert(Ph,N,2)]
        def bonus(v,h):
            u=lambda L:np.maximum(Z.C1*np.sqrt(v*L/n),Z.C2*H*L/n); b=u(min(Z.LD,Z.B*Z.IOTA))
            for m in range(D): b=np.minimum(b,u(Z.Lm[m])+(tails[m] if h+m<H else Z.C2*H*Z.LD/n))
            b[un]=H; return b
        V,pol=Z.plan(Ph,r,bonus); q0=int(V[x0].argmax()); occ=np.zeros((S,NQ),np.int64); occ[x0,q0]=mm
        for h in range(1,H+1):
            s,q=np.nonzero(occ); c=rng.multinomial(occ[s,q],Pc[s,Z.Q1[q]]); np.add.at(M,(s,Z.Q1[q]),c); nq=(q%(NQ//A))*A+pol[h][s,q]; occ=np.zeros((S,NQ),np.int64); np.add.at(occ.T,nq,c)
        return Z.evaluate(P,r,pol,q0)
    return f
def ada_tracking(Q):
    import tracking as T
    G,E,A,D,H,NQ=T.G,T.E,T.A,T.D,T.H,T.NQ; gi=np.arange(G)
    def f(M,mm,rng):
        X=np.stack([M[g*E:g*E+E,:,((g+1)%G)*E:((g+1)%G)*E+E] for g in range(G)]); N=X.sum(-1); Ph=np.where(N[...,None]>0,X/np.maximum(N,1)[...,None],1/E)
        kb=T.cert(Ph,np.where(N>0,np.minimum(1,T.CB*np.sqrt(E*T.IOTA/np.maximum(N,1))),1.),True); V,pol,_=T.plan(Ph,N,2,kb,min(T.LD,E*T.IOTA),T.TT); q0=int(V[T.R].argmax())
        occ=np.zeros((E,NQ),np.int64); occ[T.R,q0]=mm
        for h in range(1,H+1):
            x,q=np.nonzero(occ); s=(h-1)%G; t=(s+1)%G; q1=q//(NQ//A); c=rng.multinomial(occ[x,q],Q[s,x,q1]/Q[s,x,q1].sum(-1,keepdims=True)); np.add.at(M[:,:,t*E:t*E+E],(s*E+x,q1),c)
            y=(q%(NQ//A))*A+pol[h][x,q]; occ=np.zeros((E,NQ),np.int64); np.add.at(occ.T,y,c)
        return T.evaluate(Q,pol,q0)
    return f
def run(a):
    task,K,lam,seed=a
    if task=='separation':
        import separation_adaptive as Z
        P,r,V=O.sep_env(lam*np.sqrt(Z.A*Z.LD/K),seed); o=learn(P,r,0,Z.H,Z.D,K,2*Z.N,V,seed,1/60,None)   # all rows after the first step coincide: the test always passes
    elif task=='random':
        import random_mdp as Z
        P,r=Z.env(.1,min(.9,lam*np.sqrt(Z.S*Z.A*Z.LD/(K*Z.H))),seed); o=learn(P,r,0,Z.H,Z.D,K,Z.S,Z.plan(P,r)[0][0].max(),seed,Z.GROW,ada_random(P,r,Z))
    elif task[:10]=='persistent':
        import fastmem_adaptive as F, importlib.util as I
        sp=I.find_spec('random_mdp'); Z=I.module_from_spec(sp); sp.loader.exec_module(Z); Z.S,Z.B,Z.H=10,2,20   # own copy, the sizes differ
        Q,RW,e,D,H=F.persistent_env(min(.4,lam*np.sqrt(20*(8*F.LN+F.IOTA)/(K*20))),seed); P=np.zeros((10,2,10))
        for g in range(5): t=(g+1)%5; P[g*2:g*2+2,:,t*2:t*2+2]=Q[g]
        r=RW.reshape(10,2); V=F.dp(Q,RW,np.zeros((5,2,2)),D,H,False)[0][1,e].max(); o=learn(P,r,e,H,D,K,2,V,seed,F.GROW,ada_random(P,r,Z),False,task=='persistent-ada')   # x0=e=0
    else:
        import tracking as T
        P,r,Q=O.track_env(min(.9,lam*np.sqrt(T.G*T.E*2*T.LD/(K*T.H))),seed); V=T.plan(Q,np.zeros((T.G,T.E,2)),0,T.KB0,0.,T.TT)[0][T.R].max(); o=learn(P,r,T.R,T.H,T.D,K,T.E,V,seed,T.GROW,ada_tracking(Q),True)
    return (task,K,0,lam,seed)+o
def jobs(ks,sd):
    return [(t,10**(k-2),l,s) for t in ('persistent','persistent-ada') for k in ks for l in O.G5 for s in range(200+sd[0],200+sd[0]+sd[1])]+[('tracking',10**k,l,s) for k in ks for l in O.G5 for s in range(200+sd[0],200+sd[0]+sd[1])]+[('random',10**k,l,s) for k in ks for l in O.G5 for s in range(100+sd[0],100+sd[0]+sd[1])]+[('separation',10**k,l,s) for k in ks for l in (.1,.2,.4,.8) for s in range(sd[0],sd[0]+(sd[2]))]
if __name__=='__main__':
    t=time.time()
    if sys.argv[1]=='pilot':   # other seeds than in the paper
        J=jobs((7,9),(1000,4,4)); out=sys.argv[2]
    elif sys.argv[1]=='test':
        for a in [('persistent',10**6,.5,1200),('persistent',10**6,1.,1200),('persistent-ada',10**6,1.,1200),('tracking',10**9,1.,1200),('random',10**9,1.,1100),('separation',10**7,.4,1000),('separation',10**9,.4,1000)]: t=time.time(); x=run(a); print(a,x[5]/a[1]**.5,x[6:],round(time.time()-t,1),flush=True)
        sys.exit()
    else: J=jobs((7,8,9),(0,30,100)); out=sys.argv[1]
    if sys.argv[-1]=='c2': C2=.01; J=[a for a in J if a[0][:3]!='per']   # smaller event bonus
    with Pool(4) as p: json.dump(list(p.imap(run,J,chunksize=1)),open(out,'w'))
    print('sec',round(time.time()-t))
