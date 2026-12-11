import pandas as pd, numpy as np, json, sys, pickle
from replay3 import d,D,EV0,EV1,pdi,ddi,Td,Pd,grp,G,gi,order_by_p,emp_q,km_q,windows,detail
NBAR=250.0
def run(method,la,base=0.10,W=60,Ws=14,p0=0.5,clip=(0.6,3.0),nmin=80,gamma=0.02):
    qraw=d[f"q_{base}"].values; ok=~np.isnan(qraw); q=np.maximum(qraw,1.0)
    L=np.full(len(d),np.nan); TH=np.full(len(d),np.nan); alpha_t=la; reveal={}
    cal=(pdi>=D("2017-05-01"))&(pdi<D("2017-06-01"))&(ddi<D("2017-07-01"))
    aci=method in("aci_delay","aci_early")
    for t in range(D("2017-06-01"),EV1+1):
        if aci and t in reveal:
            e=np.array(reveal.pop(t)); alpha_t=float(np.clip(alpha_t+(gamma/NBAR)*np.sum(la-e),0.001,0.5))
        idx=order_by_p.get(t)
        if idx is None: continue
        lv=alpha_t if aci else la
        def cens(m):
            ev=ddi[m]<=t-1; return np.where(ev,Td[m],t-1-pdi[m])/q[m], ev.astype(int)
        cg=np.full(len(G),np.nan); thg=np.ones(len(G))
        if method=="direct": cg[:]=1.0
        elif method=="static": cg[:]=emp_q(Td[cal]/q[cal],1-lv)
        elif method in("rolling","aci_delay","aci_early"):
            m=(ddi>=t-W)&(ddi<=t-1)&ok; cg[:]=emp_q(Td[m]/q[m],1-lv)
        elif method=="km":
            m=(pdi>=t-W)&(pdi<=t-1)&ok; v,e=cens(m); cg[:]=km_q(v,e,lv)[0]
        elif method=="g_rolling":
            for g in range(len(G)):
                m=(ddi>=t-W)&(ddi<=t-1)&ok&(gi==g); cg[g]=emp_q(Td[m]/q[m],1-lv)
        elif method in("ca","ca_lane"):
            mr0=(pdi>=t-W)&(pdi<=t-Ws-1)&ok; ms0=(pdi>=t-Ws)&(pdi<=t-1)&ok
            vr,er=cens(mr0); vs,es=cens(ms0); cglob=km_q(vr,er,lv)[0]; thglob=1.0
            qs,k1=km_q(vs,es,1-p0)
            if k1: thglob=float(np.clip(qs/km_q(vr,er,1-p0)[0],*clip))
            for g in range(len(G)):
                if method=="ca": cg[g]=cglob; thg[g]=thglob; continue
                mr=mr0&(gi==g); ms=ms0&(gi==g)
                vr_g,er_g=cens(mr); cg[g]=km_q(vr_g,er_g,lv)[0] if mr.sum()>=nmin else cglob
                th=thglob
                if ms.sum()>=nmin and mr.sum()>=nmin:
                    vs_g,es_g=cens(ms); qs,k1=km_q(vs_g,es_g,1-p0)
                    if k1: th=float(np.clip(qs/km_q(vr_g,er_g,1-p0)[0],*clip))
                thg[g]=th
        c=cg*thg
        Li=np.maximum(1,np.ceil(q[idx]*c[gi[idx]])); L[idx]=Li; TH[idx]=thg[gi[idx]]
        if aci:
            err=(Td[idx]>Li).astype(float)
            rd=pdi[idx]+(Td[idx] if method=="aci_delay" else np.minimum(Td[idx],Li))+1
            for r,e in zip(rd.astype(int),err): reveal.setdefault(r,[]).append(e)
    return L,TH
EV=(pdi>=EV0)&(pdi<=EV1)
def summ(L,a):
    o=dict(cov=float((Td[EV]<=L[EV]).mean()),len=float(L[EV].mean())); o.update(detail(L,a)); return o
def match(method,target,key,lo=0.004,hi=0.45,**kw):
    f=lambda la: (lambda L:(L[EV].mean() if key=="len" else (Td[EV]<=L[EV]).mean()))(run(method,la,**kw)[0])
    for _ in range(14):
        mid=(lo+hi)/2; v=f(mid)
        # len and cov both decrease as la increases
        if v>target: lo=mid
        else: hi=mid
    la=(lo+hi)/2; L,TH=run(method,la,**kw); return la,L,TH
if __name__=="__main__":
    out={}; Ls={}
    ol=summ(Pd,0.0737); out["olist"]=ol; Ls["olist"]=Pd.copy()
    tl,tc=ol["len"],ol["cov"]; print("olist",tc,tl,flush=True)
    M=["static","rolling","aci_delay","aci_early","km","g_rolling","ca","ca_lane"]
    # (1) pre-specified targets, base model at same level
    for a in [0.10,0.05]:
        L,_=run("direct",a,base=a); out[f"fixed|direct|{a}"]=summ(L,a)
        for m in M:
            L,TH=run(m,a,base=a); out[f"fixed|{m}|{a}"]=summ(L,a); Ls[f"fixed|{m}|{a}"]=L
            if m=="ca": Ls[f"theta|{a}"]=TH
            print("fixed",m,a,round(out[f"fixed|{m}|{a}"]["cov"],4),round(out[f"fixed|{m}|{a}"]["len"],2),flush=True)
    # (2) matched on mean promise length = Olist ; (3) matched on on-time rate = Olist
    for m in M:
        la,L,_=match(m,tl,"len"); s=summ(L,la); s["la"]=la; out[f"mlen|{m}"]=s; Ls[f"mlen|{m}"]=L
        la,L,_=match(m,tc,"cov"); s=summ(L,la); s["la"]=la; out[f"mcov|{m}"]=s; Ls[f"mcov|{m}"]=L
        print("matched",m,round(out[f"mlen|{m}"]["cov"],4),round(out[f"mlen|{m}"]["cov_stress"],4),round(out[f"mlen|{m}"]["len"],2),"| eqcov len",round(out[f"mcov|{m}"]["len"],2),round(out[f"mcov|{m}"]["cov"],4),flush=True)
    L,_=run("direct",0.03,base=0.03); out["mlen|direct(0.03)"]=summ(L,0.03); Ls["mlen|direct"]=L
    json.dump(out,open("final_results.json","w"),indent=1); pickle.dump(Ls,open("final_L.pkl","wb"))
