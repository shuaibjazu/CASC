# Summarises stress_results.json: Table 9 (on-time rate of orders placed during the slowdown) and the weekly profile of Fig. 5
import json, pandas as pd, numpy as np
r=pd.DataFrame(json.load(open("stress_results.json")))
M=["static","rolling","aci_delay","km","ca","ca_lane"]
def ci(x):
    x=np.asarray(x); m=x.mean(); h=1.96*x.std(ddof=1)/np.sqrt(len(x)); return [float(m),float(m-h),float(m+h)]
rows=[]
for (k,m,dur),g in r.groupby(["kind","m","dur"],sort=False):
    row=dict(kind=k,m=float(m),dur=int(dur),n=int(len(g)))
    for me in M:
        row[me+"_win"]=float(100*g[me+"_win"].mean()); row[me+"_len"]=float(g[me+"_len"].mean())
        row[me+"_calm"]=float(100*g[me+"_calm"].mean()); row[me+"_lenafter"]=float(g[me+"_lenafter"].mean())
    row["ca_minus_rolling"]=ci(100*(g["ca_win"]-g["rolling_win"])); row["len_ca_minus_rolling"]=float((g["ca_len"]-g["rolling_len"]).mean())
    if k=="lane":
        for me in M: row[me+"_winRJ"]=float(100*g[me+"_winRJ"].mean())
        row["caL_minus_ca_RJ"]=ci(100*(g["ca_lane_winRJ"]-g["ca_winRJ"]))
    rows.append(row)
g=r[(r.kind=="scale")&(r.m==1.5)&(r.dur==42)]
weekly={me:dict(on_time=[float(100*g[f"{me}_wk{w}"].mean()) for w in range(-1,10)],length=[float(g[f"{me}_lwk{w}"].mean()) for w in range(-1,10)]) for me in ["static","rolling","km","ca"]}
json.dump(dict(table9=rows,weekly=weekly),open("stress_summary.json","w"),indent=1)
print("Table 9: on-time rate of orders placed during the slowdown (%)")
print(f"{'scenario':<18}{'static':>8}{'rolling':>8}{'ACI':>8}{'KM':>8}{'CASC':>8}   CASC - rolling (95% interval)")
for x in rows:
    d,lo,hi=x["ca_minus_rolling"]
    print(f"{x['kind']+' '+str(x['m'])+' '+str(x['dur'])+'d':<18}{x['static_win']:8.1f}{x['rolling_win']:8.1f}{x['aci_delay_win']:8.1f}{x['km_win']:8.1f}{x['ca_win']:8.1f}   {d:+.1f} ({lo:.1f} to {hi:.1f})")
