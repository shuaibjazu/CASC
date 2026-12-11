import numpy as np, pandas as pd, json, sys, time
import final
from final import run, pdi, ddi, Td, Pd, grp, G, gi, EV0, EV1, D, d, windows
Td0=Td.copy(); q=np.maximum(d["q_0.1"].values,1.0); ok=~np.isnan(d["q_0.1"].values)
W=windows(); stress=np.zeros(len(d),bool)
for s,e in W.values(): stress|=(pdi>=s)&(pdi<=e)
EVm=(pdi>=EV0)&(pdi<=EV1)
pool={g:(Td0/q)[EVm&~stress&ok&(gi==g)] for g in range(len(G))}
p70={g:np.quantile(pool[g],0.7) for g in pool}
RJ=G.index("RJ")
CFG=[("none",1.0,28)]+[("scale",m,D_) for m in (1.25,1.5,2.0) for D_ in (14,28,42)]+[("tail",1.5,28),("lane",2.0,28),("add",4.0,28)]
METH=["static","rolling","aci_delay","km","ca","ca_lane"]
def world(kind,m,Dur,seed):
    rng=np.random.default_rng(seed)
    rho=np.empty(len(d))
    for g in range(len(G)):
        idx=np.where(gi==g)[0]; rho[idx]=rng.choice(pool[g],size=len(idx),replace=True)
    T=np.maximum(1,np.rint(q*rho)); T[~ok]=Td0[~ok]
    t0=int(rng.integers(EV0+30,EV1-Dur-45)); win=(pdi>=t0)&(pdi<t0+Dur)
    if kind=="scale": T[win]=np.ceil(T[win]*m)
    elif kind=="tail":
        hit=win&(rho>np.array([p70[g] for g in gi])); T[hit]=np.ceil(T[hit]*m)
    elif kind=="lane":
        hit=win&(gi==RJ); T[hit]=np.ceil(T[hit]*m)
    elif kind=="add": T[win]=T[win]+m
    return T,t0,win
def one(args):
    ci,rep=args; kind,m,Dur=CFG[ci]
    T,t0,win=world(kind,m,Dur,1000*ci+rep)
    final.Td=T; final.ddi=pdi+T.astype(int)
    out=dict(cfg=ci,kind=kind,m=m,dur=Dur,rep=rep,t0=t0)
    after=(pdi>=t0+Dur)&(pdi<t0+Dur+28)&EVm; calm=EVm&~win&~after
    for me in METH:
        L,_=run(me,0.10)
        hit=(T<=L)
        out[me+"_win"]=float(hit[win].mean()); out[me+"_calm"]=float(hit[calm].mean()); out[me+"_all"]=float(hit[EVm].mean())
        out[me+"_len"]=float(L[EVm].mean()); out[me+"_lenwin"]=float(L[win].mean()); out[me+"_lenafter"]=float(L[after].mean()); out[me+"_lencalm"]=float(L[calm].mean())
        if kind=="lane": out[me+"_winRJ"]=float(hit[win&(gi==RJ)].mean())
        for w in range(-1,Dur//7+4):
            mk=(pdi>=t0+7*w)&(pdi<t0+7*w+7)
            out[f"{me}_wk{w}"]=float(hit[mk].mean()); out[f"{me}_lwk{w}"]=float(L[mk].mean())
    return out
if __name__=="__main__":
    if sys.argv[1]=="time":
        t=time.time(); o=one((2,0)); print(round(time.time()-t,1),"s",{k:round(v,3) for k,v in o.items() if k.endswith("_win") or k.endswith("_len")})
    else:
        from multiprocessing import Pool
        R=int(sys.argv[1]); jobs=[(ci,r) for ci in range(len(CFG)) for r in range(R)]
        with Pool(int(sys.argv[2])) as p:
            res=[]
            for i,o in enumerate(p.imap_unordered(one,jobs,chunksize=1)):
                res.append(o)
                if i%20==0: print(i,len(jobs),flush=True); json.dump(res,open("stress_results.json","w"))
        json.dump(res,open("stress_results.json","w")); print("done",len(res))
