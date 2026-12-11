# Cost of promise rules: cost per order = L + b*(T-L)^+ (in promised-day units), b = cost of one day late relative to one promised day.
# The cost-minimising reliability target is alpha = 1/b (critical ratio), so each rule is run at la = 1/b with no tuning.
import pandas as pd, numpy as np, json
from final import *
W=windows(); stress=np.zeros(len(d),bool)
for s,e in W.values(): stress|=(pdi>=s)&(pdi<=e)
wk=(pdi-EV0)//7; weeks=np.unique(wk[EV]); rng=np.random.default_rng(0)
def cost(L,b): return L+b*np.maximum(Td-L,0)
def boot(ca,cb,mask,B=2000):
    m=EV&mask
    num=pd.Series((ca-cb)[m]).groupby(wk[m]).sum().reindex(weeks,fill_value=0).values
    den=pd.Series(np.ones(m.sum())).groupby(wk[m]).sum().reindex(weeks,fill_value=0).values
    idx=rng.integers(0,len(weeks),(B,len(weeks))); bs=num[idx].sum(1)/den[idx].sum(1)
    return [float(num.sum()/den.sum()),float(np.quantile(bs,.025)),float(np.quantile(bs,.975))]
M=["static","rolling","aci_delay","km","ca","ca_lane"]; out=[]
allm=np.ones(len(d),bool)
for la in [0.20,0.10,0.05,0.03]:
    b=1/la; row=dict(alpha=la,b=b); C={}
    C["olist"]=cost(Pd,b)
    for m in M:
        L,_=run(m,la); C[m]=cost(L,b)
        row[m+"_len"]=float(L[EV].mean()); row[m+"_late"]=float((Td[EV]>L[EV]).mean()); row[m+"_tard"]=float(np.maximum(Td-L,0)[EV].mean())
    for k,c in C.items():
        row[k+"_all"]=float(c[EV].mean()); row[k+"_stress"]=float(c[EV&stress].mean()); row[k+"_calm"]=float(c[EV&~stress].mean())
    for ref in ["olist","static","rolling","aci_delay","km"]:
        row[f"ca_minus_{ref}_all"]=boot(C["ca"],C[ref],allm); row[f"ca_minus_{ref}_stress"]=boot(C["ca"],C[ref],stress)
    row["caL_minus_ca_all"]=boot(C["ca_lane"],C["ca"],allm)
    out.append(row); print(la,{k:round(row[k+"_all"],2) for k in C},"| stress",{k:round(row[k+"_stress"],2) for k in C},flush=True)
    print("   ca-rolling all",[round(x,3) for x in row["ca_minus_rolling_all"]],"stress",[round(x,3) for x in row["ca_minus_rolling_stress"]],"ca-olist",[round(x,3) for x in row["ca_minus_olist_all"]],flush=True)
json.dump(out,open("cost.json","w"),indent=1)
