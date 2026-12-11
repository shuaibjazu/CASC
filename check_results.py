# Compares the results produced on this machine with the reference results reported in the manuscript
import json, os, sys
def walk(a,b,path,out):
    if isinstance(a,dict) and isinstance(b,dict):
        for k in a:
            if k in b: walk(a[k],b[k],path+"/"+str(k),out)
            else: out.append((float("inf"),path+"/"+str(k)+" (missing)"))
    elif isinstance(a,(list,tuple)) and isinstance(b,(list,tuple)):
        if len(a)!=len(b): out.append((float("inf"),path+" (length differs)"))
        for i,(x,y) in enumerate(zip(a,b)): walk(x,y,path+"/"+str(i),out)
    elif isinstance(a,(int,float)) and isinstance(b,(int,float)) and not isinstance(a,bool):
        if a==a and b==b: out.append((abs(a-b),path))
TOL=float(sys.argv[1]) if len(sys.argv)>1 else 0.0005
ok=True
for f in ["final_results.json","analysis.json","cost.json","stress_summary.json"]:
    if not os.path.exists(f): print(f"{f}: not found here (step not run yet)"); continue
    out=[]; walk(json.load(open(os.path.join("reference",f))),json.load(open(f)),"",out)
    bad=sorted([x for x in out if x[0]>TOL],reverse=True)
    print(f"{f}: {len(out)} numbers compared, largest difference {max(x[0] for x in out):.6f}, {len(bad)} above {TOL}")
    for dlt,p in bad[:15]: print("   ",p,dlt)
    ok&=not bad
print("ALL RESULTS MATCH THE REFERENCE" if ok else "SOME RESULTS DIFFER - see the lines above")
