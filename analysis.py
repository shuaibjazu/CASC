import pandas as pd, numpy as np, json, pickle, os
from final import *
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
R=json.load(open("final_results.json")); Ls=pickle.load(open("final_L.pkl","rb")); out={}
W=windows(); stress=np.zeros(len(d),bool)
for s,e in W.values(): stress|=(pdi>=s)&(pdi<=e)
# ---- bootstrap (week blocks) of paired differences at matched promise length
wk=(pdi-EV0)//7; weeks=np.unique(wk[EV]); rng=np.random.default_rng(0)
def boot(La,Lb,mask,B=2000):
    ha=(Td<=La).astype(float); hb=(Td<=Lb).astype(float); m=EV&mask
    num=pd.Series((ha-hb)[m]).groupby(wk[m]).sum().reindex(weeks,fill_value=0).values
    den=pd.Series(np.ones(m.sum())).groupby(wk[m]).sum().reindex(weeks,fill_value=0).values
    idx=rng.integers(0,len(weeks),(B,len(weeks))); bs=num[idx].sum(1)/den[idx].sum(1)
    return dict(diff=float(num.sum()/den.sum()),lo=float(np.quantile(bs,.025)),hi=float(np.quantile(bs,.975)),p=float(2*min((bs<=0).mean(),(bs>=0).mean())))
allm=np.ones(len(d),bool)
for ref in ["olist","mlen|rolling","mlen|static","mlen|km","mlen|aci_delay","mlen|g_rolling"]:
    out[f"boot|ca-vs-{ref}|all"]=boot(Ls["mlen|ca"],Ls[ref],allm); out[f"boot|ca-vs-{ref}|stress"]=boot(Ls["mlen|ca"],Ls[ref],stress); out[f"boot|ca-vs-{ref}|calm"]=boot(Ls["mlen|ca"],Ls[ref],~stress)
# promise-length difference at equal coverage (bootstrap on length)
def bootlen(La,Lb,B=2000):
    m=EV; num=pd.Series((La-Lb)[m]).groupby(wk[m]).sum().reindex(weeks,fill_value=0).values; den=pd.Series(np.ones(m.sum())).groupby(wk[m]).sum().reindex(weeks,fill_value=0).values
    idx=rng.integers(0,len(weeks),(B,len(weeks))); bs=num[idx].sum(1)/den[idx].sum(1); return dict(diff=float(num.sum()/den.sum()),lo=float(np.quantile(bs,.025)),hi=float(np.quantile(bs,.975)))
out["bootlen|ca-vs-olist"]=bootlen(Ls["mcov|ca"],Ls["olist"]); out["bootlen|ca-vs-rolling"]=bootlen(Ls["mcov|ca"],Ls["mcov|rolling"])
# ---- per-window and per-region at matched length
for k in ["olist","mlen|static","mlen|rolling","mlen|aci_delay","mlen|km","mlen|g_rolling","mlen|ca","mlen|ca_lane","mlen|direct"]:
    L=Ls[k]; r={}
    for wname,(s,e) in W.items():
        m=(pdi>=s)&(pdi<=e); r[wname]=float((Td[m]<=L[m]).mean()); r[wname+"_n"]=int(m.sum())
    for g in G:
        m=EV&(grp==g); r["reg_"+g]=float((Td[m]<=L[m]).mean()); r["regn_"+g]=int(m.sum())
        m=EV&(grp==g)&stress; r["regS_"+g]=float((Td[m]<=L[m]).mean())
    r["late_days_mean"]=float(np.maximum(Td[EV]-L[EV],0)[Td[EV]>L[EV]].mean())
    r["cov"]=float((Td[EV]<=L[EV]).mean()); r["len"]=float(L[EV].mean()); r["len_stress"]=float(L[EV&stress].mean()); r["len_calm"]=float(L[EV&~stress].mean())
    out["detail|"+k]=r
# ---- sensitivity of CA at matched length
sens=[]
for kw in [dict(),dict(Ws=7),dict(Ws=10),dict(Ws=21),dict(p0=0.3),dict(p0=0.4),dict(p0=0.6),dict(W=45),dict(W=90),dict(clip=(0.8,2.0)),dict(base=0.05),dict(base=0.15)]:
    la,L,_=match("ca",R["olist"]["len"],"len",**kw); s=summ(L,la); sens.append(dict(cfg=str(kw) if kw else "default",cov=s["cov"],stress=s["cov_stress"],calm=s["cov_calm"],worst=s["worst_week"],len=s["len"])); print(sens[-1],flush=True)
for kw in [dict(base=0.05),dict(base=0.15)]:
    la,L,_=match("rolling",R["olist"]["len"],"len",**kw); s=summ(L,la); sens.append(dict(cfg="rolling "+str(kw),cov=s["cov"],stress=s["cov_stress"],calm=s["cov_calm"],worst=s["worst_week"],len=s["len"])); print(sens[-1],flush=True)
out["sens"]=sens
# ---- frontier
fr={}
for m in ["static","rolling","km","ca"]:
    fr[m]=[]
    for la in [0.20,0.15,0.12,0.10,0.08,0.065,0.05,0.04,0.03,0.02]:
        L,_=run(m,la); fr[m].append((float(L[EV].mean()),float((Td[EV]<=L[EV]).mean()),float((Td[EV&stress]<=L[EV&stress]).mean())))
out["frontier"]=fr
# ---- reviews
rv=pd.read_csv(os.path.join(os.environ.get("OLIST_DIR",".."),"olist_order_reviews_dataset.csv")).groupby("order_id").review_score.mean()
e=d[EV].copy(); e["score"]=e.order_id.map(rv); e["dl"]=e.Td-e.Pd
out["review"]=dict(on_time=float(e[e.dl<=0].score.mean()),late=float(e[e.dl>0].score.mean()),late1_3=float(e[(e.dl>0)&(e.dl<=3)].score.mean()),late4_7=float(e[(e.dl>3)&(e.dl<=7)].score.mean()),late8=float(e[e.dl>7].score.mean()),
   one_star_on=float((e[e.dl<=0].score<=1).mean()),one_star_late=float((e[e.dl>0].score<=1).mean()),n_scored=int(e.score.notna().sum()))
# ---- stage decomposition
e["R"]=e.Td-e.Hd; st=[]
for name,m in [("Calm weeks",~stress[EV])]+[(k,((e.pd_i>=s)&(e.pd_i<=en)).values) for k,(s,en) in W.items()]:
    x=e[m]; st.append(dict(period=name,n=len(x),late=float((x.Td>x.Pd).mean()),H50=float(x.Hd.median()),H90=float(x.Hd.quantile(.9)),R50=float(x.R.median()),R90=float(x.R.quantile(.9)),P50=float(x.Pd.median())))
out["stage"]=st
reg=[]
for g in G:
    x=e[grp[EV]==g]; xs=x[stress[EV][grp[EV]==g]]; xc=x[~stress[EV][grp[EV]==g]]
    reg.append(dict(g=g,n=len(x),late_calm=float((xc.Td>xc.Pd).mean()),late_stress=float((xs.Td>xs.Pd).mean()),R50_calm=float(xc.R.median()),R50_stress=float(xs.R.median())))
out["region"]=reg
out["data"]=dict(n_eval=int(EV.sum()),n_stress=int((EV&stress).sum()),n_all=len(d),olist_len_med=float(np.median(Pd[EV])),Td_med=float(np.median(Td[EV])),Td_mean=float(Td[EV].mean()),Td_q90=float(np.quantile(Td[EV],.9)))
json.dump(out,open("analysis.json","w"),indent=1)
# ---- figures
plt.rcParams.update({"font.size":9,"font.family":"DejaVu Sans"})
TH=Ls["theta|0.1"]; days=np.arange(EV0,EV1+1); day0=d.pday.min()
thd=pd.Series(TH[EV]).groupby(pdi[EV]).first(); dates=[day0+pd.Timedelta(days=int(x)) for x in thd.index]
wkl=pd.Series((Td>Pd)[EV].astype(float)).groupby(wk[EV]).mean(); wdates=[day0+pd.Timedelta(days=int(EV0+7*w+3)) for w in wkl.index]
fig,ax=plt.subplots(2,1,figsize=(6.5,4.2),sharex=True)
for a in ax:
    for s,en in W.values(): a.axvspan(day0+pd.Timedelta(days=s),day0+pd.Timedelta(days=en),color="0.85",lw=0)
ax[0].plot(wdates,100*wkl.values,color="#b2182b",lw=1.4); ax[0].set_ylabel("Late orders (%)")
ax[1].plot(dates,thd.values,color="#2166ac",lw=1.2); ax[1].axhline(1,color="k",lw=.6,ls=":"); ax[1].set_ylabel("Slowdown factor")
fig.autofmt_xdate(); fig.tight_layout(); fig.savefig("fig_timeline.png",dpi=300); plt.close()
fig,ax=plt.subplots(1,2,figsize=(6.5,3))
sty={"static":("Static conformal","#7570b3","s"),"rolling":("Rolling conformal","#d95f02","^"),"km":("Censored calibration only","#66a61e","v"),"ca":("Proposed","#2166ac","o")}
for j,(col,ttl) in enumerate([(1,"All orders"),(2,"Disruption windows")]):
    for m,(lab,c,mk) in sty.items():
        a=np.array(fr[m]); ax[j].plot(a[:,0],100*a[:,col],marker=mk,ms=3.5,lw=1,color=c,label=lab)
    ax[j].plot([R["olist"]["len"]],[100*(R["olist"]["cov"] if col==1 else R["olist"]["cov_stress"])],marker="*",ms=11,color="k",ls="",label="Platform quoted dates")
    ax[j].set_xlabel("Mean promise length (days)"); ax[j].set_title(ttl,fontsize=9); ax[j].set_xlim(17,34)
ax[0].set_ylabel("On-time rate (%)"); ax[1].legend(fontsize=7,frameon=False,loc="lower right")
fig.tight_layout(); fig.savefig("fig_frontier.png",dpi=300); plt.close()
fig,ax=plt.subplots(figsize=(6.5,2.8))
for s,en in W.values(): ax.axvspan(day0+pd.Timedelta(days=s),day0+pd.Timedelta(days=en),color="0.85",lw=0)
for k,lab,c in [("olist","Platform quoted dates","k"),("mlen|rolling","Rolling conformal","#d95f02"),("mlen|ca","Proposed","#2166ac")]:
    wc=pd.Series((Td<=Ls[k])[EV].astype(float)).groupby(wk[EV]).mean(); ax.plot(wdates,100*wc.values,lw=1.2,color=c,label=lab)
ax.set_ylabel("Weekly on-time rate (%)"); ax.legend(fontsize=7,frameon=False,loc="lower left"); fig.autofmt_xdate(); fig.tight_layout(); fig.savefig("fig_weekly.png",dpi=300); plt.close()
print("done")
