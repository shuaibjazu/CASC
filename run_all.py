# Runs the whole pipeline in order. Usage:
#   python run_all.py            main experiments, figures 1-4 and the comparison with the reference results
#   python run_all.py stress 4   the above plus the stress test on 4 parallel workers (long)
import subprocess, sys, time
steps=[["features.py"],["base2.py"],["final.py"],["analysis.py"],["cost.py"],["figs.py"]]
if len(sys.argv)>1 and sys.argv[1]=="stress":
    steps+=[["stress.py","30",sys.argv[2] if len(sys.argv)>2 else "2"],["stress_table.py"],["fig5.py"]]
steps+=[["check_results.py"]]
if __name__=="__main__":
    for s in steps:
        t=time.time(); print("=== running",*s,flush=True)
        if subprocess.run([sys.executable]+s).returncode!=0: sys.exit("stopped: "+s[0]+" failed")
        print(f"=== {s[0]} finished in {(time.time()-t)/60:.1f} min",flush=True)
