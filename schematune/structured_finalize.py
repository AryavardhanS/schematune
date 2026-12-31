"""Finalize a compute-bounded alternate learning-rate trial on a disjoint holdout."""
from __future__ import annotations
import argparse,ast,json,math,time
from pathlib import Path
from .structured import BASE,REV,dataset,load_model,evaluate,save
from .quantization import model_bytes,replace_int4

def wilson(k,n):
    z=1.95996398454;p=k/n;den=1+z*z/n
    mid=(p+z*z/(2*n))/den;half=z*math.sqrt(p*(1-p)/n+z*z/(4*n*n))/den
    return [max(0,mid-half),min(1,mid+half)]

def paired(x,y):
    a={c["id"]:c for c in x["cases"]};b={c["id"]:c for c in y["cases"]}
    assert a.keys()==b.keys()
    ids=[i for i in a if a[i]["gold_ok"] and b[i]["gold_ok"]]
    win=sum(b[i]["correct"] and not a[i]["correct"] for i in ids);loss=sum(a[i]["correct"] and not b[i]["correct"] for i in ids)
    n=win+loss;p=min(1.,2*sum(math.comb(n,k) for k in range(min(win,loss)+1))/2**n) if n else 1.
    return {"eligible":len(ids),"candidate_only_correct":win,"baseline_only_correct":loss,"difference_pp":100*(win-loss)/len(ids),"mcnemar_exact_two_sided_p":p}

def main():
    import torch
    from transformers import AutoTokenizer
    p=argparse.ArgumentParser();p.add_argument("--base",default=BASE);p.add_argument("--data",required=True);p.add_argument("--initial",required=True)
    p.add_argument("--alternate",required=True);p.add_argument("--alternate-log",required=True);p.add_argument("--output",required=True);p.add_argument("--threads",type=int,default=4)
    a=p.parse_args();torch.set_num_threads(a.threads);torch.set_num_interop_threads(1)
    initial=Path(a.initial);base_summary=json.loads((initial/"summary.json").read_text());cfg=base_summary["config"];seed=cfg["seed"];out=Path(a.output);out.mkdir(parents=True,exist_ok=True)
    tok=AutoTokenizer.from_pretrained(a.base,**({"revision":REV} if a.base==BASE else {}))
    dev=dataset(a.data,"dev",cfg["dev_n"],seed+1,tok)
    manifest=json.loads((initial/"sample_manifest.json").read_text());assert [x["id"] for x in dev]==manifest["dev"]
    alt_hist=[ast.literal_eval(line.split(" ",1)[1]) for line in Path(a.alternate_log).read_text().splitlines() if line.startswith("lr5e-4 {")]
    opts={"initial-3epochs":initial/"last.safetensors","alternate-2epochs":Path(a.alternate)}
    thresholds=[None,.35,.5,.65]
    study={"note":"Alternate 5-epoch run stopped at 2 completed epochs due CPU compute budget. Initial and alternate differ in LR and epochs; not a controlled LR-only ablation. No alternate test performance used to select the checkpoint.",
           "base":BASE,"revision":REV,"train_n":cfg["train_n"],"dev_n":cfg["dev_n"],"alternate_completed_epochs":len(alt_hist),"alternate_history":alt_hist,"trials":{}}
    for label,path in opts.items():
        m,_=load_model(a.base,path,"last")
        scores=[(th,evaluate(m,dev,threshold=th)["metrics"]["execution_accuracy"]) for th in thresholds]
        th,acc=max(scores,key=lambda x:x[1])
        study["trials"][label]={"lr":.0005 if label.startswith("alternate") else cfg["lr"],
            "epochs":len(alt_hist) if label.startswith("alternate") else cfg["epochs"],"dev_accuracy":acc,"threshold":th,"threshold_sweep":scores}
    selected=max(study["trials"],key=lambda n:study["trials"][n]["dev_accuracy"]);winner=study["trials"][selected]
    study["selected_checkpoint"]=selected;study["selected_threshold"]=winner["threshold"]
    (out/"best.safetensors").write_bytes(opts[selected].read_bytes());print("selected",selected,winner,flush=True)
    # Now access a new, nonoverlapping sample from test.
    excluded={x["table_id"] for x in json.loads((initial/"last.json").read_text())["cases"]}
    test=dataset(a.data,"test",500,seed+2,tok,excluded)
    assert not excluded&{d["table_id"] for d in test}
    save(out/"manifest.json",{"base":BASE,"revision":REV,"seed":seed+2,"train_ids":manifest["train"],"dev_ids":manifest["dev"],"excluded_test_table_ids":sorted(excluded),"test_ids":[x["id"] for x in test],"test_table_ids":[x["table_id"] for x in test]})
    runs={}
    for label,path,mode,th in [("heuristic",None,None,None),("frozen",initial/"frozen.safetensors","frozen",base_summary["trials"]["frozen"]["chosen_threshold"]),("selected",out/"best.safetensors","last",winner["threshold"])]:
        m=None if path is None else load_model(a.base,path,mode)[0]
        r=evaluate(m,test,threshold=th);save(out/f"{label}.json",r);runs[label]=r
        n=r["metrics"]["eligible"];k=r["metrics"]["correct"];study[label]={**r["metrics"],"wilson_95":wilson(k,n)}
        print(label,study[label],flush=True)
    study["paired_vs_heuristic"]=paired(runs["heuristic"],runs["selected"]);study["paired_vs_frozen"]=paired(runs["frozen"],runs["selected"])
    save(out/"study.json",study)
    quant={}
    for label in ("fp32","int8","int4"):
        m,_=load_model(a.base,out/"best.safetensors","last")
        if label=="int8":m=torch.ao.quantization.quantize_dynamic(m,{torch.nn.Linear},dtype=torch.qint8)
        if label=="int4":m=replace_int4(m)
        evaluate(m,test[:16],threshold=winner["threshold"])
        r=evaluate(m,test,threshold=winner["threshold"]);save(out/f"quant-{label}.json",r)
        quant[label]={**r["metrics"],"serialized_state_bytes":model_bytes(m)};print(label,quant[label],flush=True)
    save(out/"quantization.json",{"threads":a.threads,"batch":32,"variants":quant,"note":"Batched forward+decode latency, no table preprocessing/execution. Dynamic INT8 linear kernels; INT4 packed storage, FP32 compute. Embeddings FP32; state bytes include serialization overhead."})
if __name__=="__main__":main()
