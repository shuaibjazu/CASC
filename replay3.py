import pandas as pd, numpy as np, sys
d=pd.read_pickle("orders_pred2.pkl")
day0=d.pday.min(); D=lambda s:(pd.Timestamp(s)-day0).days
EV0,EV1=D("2017-07-01"),D("2018-07-31")
pdi=d.pd_i.values; ddi=d.dd_i.values; Td=d.Td.values.astype(float); Pd=d.Pd.values.astype(float)
REG={"SP":"SP","RJ":"RJ","MG":"MG","ES":"ES","RS":"S","PR":"S","SC":"S","DF":"CW","GO":"CW","MT":"CW","MS":"CW"}
NE=["BA","PE","CE","MA","PB","RN","AL","PI","SE"]
grp=d.customer_state.astype(str).map(lambda s:REG.get(s,"NE" if s in NE else "N")).values
G=sorted(set(grp)); gi=np.array([G.index(x) for x in grp])
order_by_p={}
for i,p in enumerate(pdi): order_by_p.setdefault(p,[]).append(i)
order_by_p={k:np.array(v) for k,v in order_by_p.items()}
def emp_q(s,level):
    n=len(s)
    if n==0: return np.nan
    k=int(np.ceil((n+1)*level))
    return np.max(s) if k>n else np.partition(s,k-1)[k-1]
def km_q(val,event,alpha):
    od=np.lexsort((1-event,val)); v=val[od]; e=event[od]; n=len(v)
    if n==0: return np.nan,False
    # vectorised KM with tie groups
    uv,first=np.unique(v,return_index=True); dth=np.add.reduceat(e,first); atr=n-first
    S=np.cumprod(1-dth/atr); k=np.argmax(S<=alpha)
    if S[k]<=alpha: return uv[k],True
    return v[-1],False
def windows(): return {"BF2017":(D("2017-11-20"),D("2017-12-10")),"FebMar2018":(D("2018-02-12"),D("2018-03-18")),"May2018":(D("2018-05-14"),D("2018-05-20"))}
def detail(L,a):
    ev=(pdi>=EV0)&(pdi<=EV1); res={}
    stress=np.zeros(len(d),bool)
    for k,(s,e) in windows().items():
        m=(pdi>=s)&(pdi<=e); stress|=m; res["cov_"+k]=float((Td[m]<=L[m]).mean()); res["len_"+k]=float(L[m].mean())
    m=ev&stress; res["cov_stress"]=float((Td[m]<=L[m]).mean()); res["len_stress"]=float(L[m].mean())
    m=ev&~stress; res["cov_calm"]=float((Td[m]<=L[m]).mean()); res["len_calm"]=float(L[m].mean())
    wk=(pdi[ev]-EV0)//7; hit=pd.Series(Td[ev]<=L[ev]); wc=hit.groupby(wk).mean(); wn=hit.groupby(wk).size(); wc=wc[wn>=200]
    res["worst_week"]=float(wc.min()); res["weeks_below_5pt"]=int((wc<(1-a)-0.05).sum()); res["shortfall"]=float(np.maximum((1-a)-wc,0).mean())
    gc=pd.Series(Td[ev]<=L[ev]).groupby(grp[ev]).mean(); res["min_group_cov"]=float(gc.min()); res["group_gap"]=float(gc.max()-gc.min())
    ms=ev&stress; gs=pd.Series(Td[ms]<=L[ms]).groupby(grp[ms]).mean(); res["min_group_cov_stress"]=float(gs.min())
    return res
def run(a,method,W=60,Ws=14,p0=0.5,clip=(0.6,3.0),nmin=80,ret=False):
    q=np.maximum(d[f"q_{a}"].values,1.0); ok=~np.isnan(d[f"q_{a}"].values)
    L=np.full(len(d),np.nan); hist=[]
    for t in range(EV0,EV1+1):
        idx=order_by_p.get(t)
        if idx is None: continue
        def cens(m):
            ev=ddi[m]<=t-1; return np.where(ev,Td[m],t-1-pdi[m])/q[m], ev.astype(int)
        cg=np.full(len(G),np.nan); thg=np.ones(len(G))
        if method=="direct": cg[:]=1.0
        elif method=="mrolling":
            m=(ddi>=t-W)&(ddi<=t-1)&ok; cg[:]=emp_q(Td[m]/q[m],1-a)
        elif method=="mkm":
            m=(pdi>=t-W)&(pdi<=t-1)&ok; v,e=cens(m); cg[:]=km_q(v,e,a)[0]
        elif method=="g_rolling":
            for g in range(len(G)):
                m=(ddi>=t-W)&(ddi<=t-1)&ok&(gi==g); cg[g]=emp_q(Td[m]/q[m],1-a)
        elif method=="g_km":
            for g in range(len(G)):
                m=(pdi>=t-W)&(pdi<=t-1)&ok&(gi==g); v,e=cens(m); cg[g]=km_q(v,e,a)[0]
        elif method in("ca_scale","g_scale","g_scale_refglobal"):
            mr0=(pdi>=t-W)&(pdi<=t-Ws-1)&ok; ms0=(pdi>=t-Ws)&(pdi<=t-1)&ok
            vr,er=cens(mr0); vs,es=cens(ms0); cglob=km_q(vr,er,a)[0]; thglob=1.0
            qs,k1=km_q(vs,es,1-p0)
            if k1: thglob=float(np.clip(qs/km_q(vr,er,1-p0)[0],*clip))
            for g in range(len(G)):
                if method=="ca_scale": cg[g]=cglob; thg[g]=thglob; continue
                mr=mr0&(gi==g); ms=ms0&(gi==g)
                vr_g,er_g=cens(mr); cg[g]=km_q(vr_g,er_g,a)[0] if mr.sum()>=nmin else cglob
                th=thglob
                if ms.sum()>=nmin and mr.sum()>=nmin:
                    vs_g,es_g=cens(ms); qs,k1=km_q(vs_g,es_g,1-p0)
                    if k1: th=float(np.clip(qs/km_q(vr_g,er_g,1-p0)[0],*clip))
                thg[g]=th
        c=cg*thg
        L[idx]=np.maximum(1,np.ceil(q[idx]*c[gi[idx]]))
        hist.append((t,*thg))
    ev=(pdi>=EV0)&(pdi<=EV1)
    out=dict(method=method,alpha=a,cov=float((Td[ev]<=L[ev]).mean()),len=float(L[ev].mean())); out.update(detail(L,a))
    return (out,L,hist) if ret else out
if __name__=="__main__":
    rows=[]; ev=(pdi>=EV0)&(pdi<=EV1)
    r=dict(method="olist",alpha=np.nan,cov=float((Td[ev]<=Pd[ev]).mean()),len=float(Pd[ev].mean())); r.update(detail(Pd,1-r["cov"])); rows.append(r); print(r)
    for a in [0.15,0.10,0.075,0.05,0.03]:
        for m in ["direct","mrolling","mkm","ca_scale","g_rolling","g_km","g_scale"]:
            o=run(a,m); rows.append(o)
            print(f"{m:10s} {a} cov {o['cov']:.4f} len {o['len']:.2f} stress {o['cov_stress']:.4f} calm {o['cov_calm']:.4f} worst {o['worst_week']:.3f} below {o['weeks_below_5pt']} minG {o['min_group_cov']:.3f} minGstress {o['min_group_cov_stress']:.3f}",flush=True)
    pd.DataFrame(rows).to_csv("results_lane.csv",index=False)
