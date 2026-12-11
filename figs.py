import pandas as pd, numpy as np, json, pickle
from final import *
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
plt.rcParams.update({"font.size":9,"font.family":"DejaVu Sans","pdf.fonttype":42})
A=json.load(open("analysis.json")); R=json.load(open("final_results.json")); Ls=pickle.load(open("final_L.pkl","rb")); fr=A["frontier"]
W=windows(); stress=np.zeros(len(d),bool)
for s,e in W.values(): stress|=(pdi>=s)&(pdi<=e)
wk=(pdi-EV0)//7; day0=d.pday.min()
def save(fig,name):
    fig.savefig(name+".pdf"); fig.savefig(name+".png",dpi=600); plt.close(fig)
# Fig 1 schematic
def schematic(ax):
    ax.axis("off"); ax.set_xlim(0,100); ax.set_ylim(0,48)
    EC="#2b4a7a"; OR="#b35806"
    def box(x,y,w,h,t,c="#e8eef7",ec=EC):
        ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle="round,pad=0.3",fc=c,ec=ec,lw=1)); ax.text(x+w/2,y+h/2,t,ha="center",va="center",fontsize=8)
    def line(pts,c=EC,ls="-",head=True):
        xs,ys=zip(*pts)
        if len(pts)>2 or not head: ax.plot(xs[:len(pts)-1 if head else None],ys[:len(pts)-1 if head else None],color=c,lw=1,ls=ls,solid_capstyle="butt")
        if head: ax.annotate("",xy=pts[-1],xytext=pts[-2],arrowprops=dict(arrowstyle="-|>",color=c,lw=1,ls=ls,shrinkA=0,shrinkB=0))
    ax.add_patch(FancyBboxPatch((34.5,1.5),27,40.5,boxstyle="round,pad=0.3",fc="none",ec="0.6",lw=0.8,ls=(0,(4,3))))
    for x,t in [(12,"Order data"),(48,"CASC"),(87,"Output")]: ax.text(x,45.5,t,ha="center",va="center",fontsize=8.5,fontweight="bold")
    box(2,31,20,8,"New order\nat checkout","#f2f2f2","0.35"); box(2,17,20,8,"Delivered orders","#f2f2f2","0.35"); box(2,3,20,8,"In-transit orders","#fdebd3",OR)
    box(37,31,22,8,"Base quantile\nmodel"); box(37,17,22,8,"Censored\ncalibration"); box(37,3,22,8,"Slowdown\nfactor")
    box(76,17,22,8,"Delivery-date\npromise","#dcebd5","#3b7a2b")
    line([(22.6,35),(36.4,35)],"0.35")                                   # new order -> base model
    line([(22.6,22.5),(27,22.5),(27,33),(36.4,33)],"0.35")                # delivered -> base model
    line([(27,22.5),(36.4,22.5)],"0.35")                                  # delivered -> calibration
    line([(27,22.5),(27,8.5),(36.4,8.5)],"0.35")                          # delivered -> slowdown factor
    line([(22.6,5.5),(36.4,5.5)],OR,"--")                                 # in transit -> slowdown factor
    line([(31,5.5),(31,19.5),(36.4,19.5)],OR,"--")                        # in transit -> calibration
    line([(48,30.4),(48,25.6)]); line([(48,16.4),(48,11.6)])              # base -> calibration -> slowdown
    line([(59.6,21),(75.4,21)])                                           # calibration -> promise
    line([(59.6,35),(68,35),(68,23.5),(75.4,23.5)])                       # base -> promise
    line([(59.6,7),(68,7),(68,18.5),(75.4,18.5)])                         # slowdown -> promise
fig,ax=plt.subplots(figsize=(6.5,2.9)); schematic(ax); fig.subplots_adjust(0.01,0.01,0.99,0.99); save(fig,"Figure_1")
# Fig 2 frontier
fig,ax=plt.subplots(1,2,figsize=(6.5,3))
sty={"static":("Static conformal","#7570b3","s"),"rolling":("Rolling conformal","#d95f02","^"),"km":("Censored calibration only","#66a61e","v"),"ca":("Proposed","#2166ac","o")}
for j,(col,ttl) in enumerate([(1,"All orders"),(2,"Disruption windows")]):
    for m,(lab,c,mk) in sty.items():
        a=np.array(fr[m]); ax[j].plot(a[:,0],100*a[:,col],marker=mk,ms=3.5,lw=1,color=c,label=lab)
    ax[j].plot([R["olist"]["len"]],[100*(R["olist"]["cov"] if col==1 else R["olist"]["cov_stress"])],marker="*",ms=11,color="k",ls="",label="Platform quoted dates")
    ax[j].set_xlabel("Mean promise length (days)"); ax[j].set_title(ttl,fontsize=9); ax[j].set_xlim(17,34)
ax[0].set_ylabel("On-time rate (%)"); ax[1].legend(fontsize=7,frameon=False,loc="lower right"); fig.tight_layout(); save(fig,"Figure_2")
# Fig 3 timeline
TH=Ls["theta|0.1"]; thd=pd.Series(TH[EV]).groupby(pdi[EV]).first(); dates=[day0+pd.Timedelta(days=int(x)) for x in thd.index]
wkl=pd.Series((Td>Pd)[EV].astype(float)).groupby(wk[EV]).mean(); wdates=[day0+pd.Timedelta(days=int(EV0+7*w+3)) for w in wkl.index]
fig,ax=plt.subplots(2,1,figsize=(6.5,4.2),sharex=True)
for a in ax:
    for s,en in W.values(): a.axvspan(day0+pd.Timedelta(days=s),day0+pd.Timedelta(days=en),color="0.85",lw=0)
ax[0].plot(wdates,100*wkl.values,color="#b2182b",lw=1.4); ax[0].set_ylabel("Late orders (%)")
ax[1].plot(dates,thd.values,color="#2166ac",lw=1.2); ax[1].axhline(1,color="k",lw=.6,ls=":"); ax[1].set_ylabel("Slowdown factor")
fig.autofmt_xdate(); fig.tight_layout(); save(fig,"Figure_3")
# Fig 4 weekly
fig,ax=plt.subplots(figsize=(6.5,2.8))
for s,en in W.values(): ax.axvspan(day0+pd.Timedelta(days=s),day0+pd.Timedelta(days=en),color="0.85",lw=0)
for k,lab,c in [("olist","Platform quoted dates","k"),("mlen|rolling","Rolling conformal","#d95f02"),("mlen|ca","Proposed","#2166ac")]:
    wc=pd.Series((Td<=Ls[k])[EV].astype(float)).groupby(wk[EV]).mean(); ax.plot(wdates,100*wc.values,lw=1.2,color=c,label=lab)
ax.set_ylabel("Weekly on-time rate (%)"); ax.legend(fontsize=7,frameon=False,loc="lower left"); fig.autofmt_xdate(); fig.tight_layout(); save(fig,"Figure_4")
# Graphical abstract (landscape)
fig=plt.figure(figsize=(9,3.6)); a1=fig.add_axes([0.02,0.08,0.56,0.8]); schematic(a1)
a2=fig.add_axes([0.66,0.2,0.32,0.62])
labs=["Platform\nquoted dates","Rolling\nconformal","Proposed"]; vals=[100*R["olist"]["cov_stress"],100*R["mlen|rolling"]["cov_stress"],100*R["mlen|ca"]["cov_stress"]]
b=a2.bar(labs,vals,color=["0.35","#d95f02","#2166ac"],width=0.6)
for r,v in zip(b,vals): a2.text(r.get_x()+r.get_width()/2,v+0.3,f"{v:.1f}%",ha="center",fontsize=9)
a2.set_ylim(75,92); a2.set_ylabel("On time in disruptions (%)"); a2.spines[["top","right"]].set_visible(False)
a2.set_title("Equal mean promise length",fontsize=9)
fig.savefig("Graphical_Abstract.pdf"); fig.savefig("Graphical_Abstract.png",dpi=300); plt.close(fig)
from PIL import Image
for f in ["Figure_1","Figure_2","Figure_3","Figure_4","Graphical_Abstract"]: print(f,Image.open(f+".png").size, [round(v,1) for v in vals] if f=="Graphical_Abstract" else "")
