# Figure 5: weekly on-time rate and promise length for a simulated six-week slowdown of factor 1.5
import json, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
plt.rcParams.update({"font.size":9,"font.family":"DejaVu Sans","pdf.fonttype":42})
r=pd.DataFrame(json.load(open("stress_results.json"))); g=r[(r.kind=="scale")&(r.m==1.5)&(r.dur==42)]
wks=list(range(-1,10)); fig,ax=plt.subplots(1,2,figsize=(6.5,2.9))
sty={"static":("Static conformal","#7570b3","s"),"rolling":("Rolling conformal","#d95f02","^"),"km":("Censored calibration only","#66a61e","v"),"ca":("Proposed","#2166ac","o")}
for a in ax: a.axvspan(0.5,6.5,color="0.88",lw=0)
for me,(lab,c,mk) in sty.items():
    ax[0].plot([w+1 for w in wks],[100*g[f"{me}_wk{w}"].mean() for w in wks],marker=mk,ms=3.5,lw=1,color=c,label=lab)
    ax[1].plot([w+1 for w in wks],[g[f"{me}_lwk{w}"].mean() for w in wks],marker=mk,ms=3.5,lw=1,color=c)
ax[0].axhline(90,color="k",lw=.6,ls=":"); ax[0].set_ylabel("On-time rate (%)"); ax[1].set_ylabel("Mean promise length (days)")
ax[0].set_ylim(52,100)
for a in ax: a.set_xlabel("Week (slowdown in weeks 1–6)"); a.set_xticks(range(0,11,2))
ax[0].legend(fontsize=6.5,frameon=False,loc="lower right"); fig.tight_layout(); fig.savefig("Figure_5.pdf"); fig.savefig("Figure_5.png",dpi=600)
