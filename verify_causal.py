"""Recompute the released default causal study and compare recursively."""
import json
import math
from pathlib import Path
from causal_study import run

def compare(a,b,path="root"):
    if type(a) is not type(b):
        raise AssertionError(f"type mismatch at {path}")
    if isinstance(a,dict):
        if a.keys()!=b.keys():
            raise AssertionError(f"keys differ at {path}")
        for k in a: compare(a[k],b[k],f"{path}.{k}")
    elif isinstance(a,list):
        if len(a)!=len(b): raise AssertionError(f"length mismatch at {path}")
        for i,(x,y) in enumerate(zip(a,b)): compare(x,y,f"{path}[{i}]")
    elif isinstance(a,float):
        if not math.isclose(a,b,rel_tol=1e-10,abs_tol=1e-10):
            raise AssertionError(f"numeric mismatch at {path}")
    elif a!=b:
        raise AssertionError(f"value mismatch at {path}")

if __name__=="__main__":
    fixture=json.loads(Path(__file__).with_name("causal_results.json").read_text())
    actual=run()
    compare(fixture,actual)
    print(f"Reproduced {actual['successful_specification_runs']} specification runs")
