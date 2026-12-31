"""Predeclared learning-rate/epoch study selected solely on development execution.

The final evaluation uses 500 additional distinct test tables, excluding all
tables used by the initial 500-case exploratory comparison.
"""
from __future__ import annotations
import argparse,json,random,time
from pathlib import Path
from .structured import BASE,REV,dataset,model_class,collate,losses,evaluate,save,load_model

def main():
    import torch
    from transformers import AutoTokenizer
    from safetensors.torch import save_file,load_file
    p=argparse.ArgumentParser();p.add_argument("--base",default=BASE);p.add_argument("--data",required=True);p.add_argument("--initial",required=True);p.add_argument("--output",required=True);p.add_argument("--threads",type=int,default=6);a=p.parse_args()
    torch.set_num_threads(a.threads);torch.set_num_interop_threads(1)
    initial=Path(a.initial);cfg=json.loads((initial/"summary.json").read_text())["config"]
    seed=cfg["seed"];batch=cfg["batch"]
    kwargs={"revision":REV} if a.base==BASE else {}
    tok=AutoTokenizer.from_pretrained(a.base,**kwargs)
    tr=dataset(a.data,"train",cfg["train_n"],seed,tok);de=dataset(a.data,"dev",cfg["dev_n"],seed+1,tok)
    mf=json.loads((initial/"sample_manifest.json").read_text())
    assert [d["id"] for d in tr]==mf["train"] and [d["id"] for d in de]==mf["dev"]
    excluded={d["table_id"] for d in json.loads((initial/"last.json").read_text())["cases"]}
    root=Path(a.output);root.mkdir(parents=True,exist_ok=True)
    reports={"seed":seed,"train_n":len(tr),"dev_n":len(de),"batch":batch,"trials":{},"selection":"highest held-out dev execution accuracy; ties prefer smaller epoch budget; threshold chosen on development only"}
    best=(-1,None,None)
    thresholds=[None,.35,.5,.65]
    print("prepared matched train/dev, test deferred",flush=True)
    for name,lr,epochs in [("lr5e-4",.0005,5),("lr1e-3",.001,5)]:
        torch.manual_seed(seed);rng=random.Random(seed)
        m=model_class()(a.base,"last");params=[p for p in m.parameters() if p.requires_grad]
        opt=torch.optim.AdamW(params,lr=lr,weight_decay=.01);history=[];best_epoch=(-1,None);t=time.perf_counter()
        for ep in range(epochs):
            m.train();order=list(range(len(tr)));rng.shuffle(order);ls=0.
            for l in range(0,len(order),batch):
                x=collate([tr[i] for i in order[l:l+batch]],torch);opt.zero_grad(set_to_none=True)
                loss=losses(m(x),x,torch);loss.backward();torch.nn.utils.clip_grad_norm_(params,1.0);opt.step();ls+=float(loss.detach())*len(x["ids"])
            dev=evaluate(m,de)["metrics"];history.append({"epoch":ep+1,"train_loss":ls/len(tr),"dev_accuracy":dev["execution_accuracy"]})
            print(name,history[-1],flush=True)
            if dev["execution_accuracy"]>best_epoch[0]:
                best_epoch=(dev["execution_accuracy"],ep+1)
                save_file({n:p.detach().cpu().contiguous().clone() for n,p in m.named_parameters() if p.requires_grad},str(root/f"{name}.safetensors"))
        m.load_state_dict(load_file(str(root/f"{name}.safetensors")),strict=False)
        threshold_scores=[(v,evaluate(m,de,threshold=v)["metrics"]["execution_accuracy"]) for v in thresholds]
        threshold,score=max(threshold_scores,key=lambda x:x[1])
        reports["trials"][name]={"lr":lr,"epochs":epochs,"best_epoch":best_epoch[1],"history":history,"dev_thresholds":threshold_scores,"threshold":threshold,"dev_accuracy":score,"elapsed_s":round(time.perf_counter()-t,2)}
        if score>best[0]:best=(score,name,threshold)
        save(root/"study.json",reports);del m
    # Initial three-epoch setting is also eligible; its test metrics do not enter selection.
    init_m,_=load_model(a.base,initial/"last.safetensors","last")
    threshold_scores=[(v,evaluate(init_m,de,threshold=v)["metrics"]["execution_accuracy"]) for v in thresholds]
    threshold,score=max(threshold_scores,key=lambda x:x[1])
    reports["trials"]["initial-3epochs"]={"lr":cfg["lr"],"epochs":cfg["epochs"],"dev_thresholds":threshold_scores,"threshold":threshold,"dev_accuracy":score}
    if score>=best[0]:best=(score,"initial-3epochs",threshold)
    score,name,threshold=best
    src=initial/"last.safetensors" if name=="initial-3epochs" else root/f"{name}.safetensors"
    (root/"best.safetensors").write_bytes(src.read_bytes())
    reports["selected"]={"name":name,"dev_accuracy":score,"threshold":threshold}
    save(root/"study.json",reports)
    print("selected",reports["selected"],flush=True)
    # Access final held-out dataset only after checkpoint selection.
    te=dataset(a.data,"test",500,seed+2,tok,excluded)
    assert not excluded&{d["table_id"] for d in te}
    save(root/"final_manifest.json",{"base":BASE,"revision":REV,"train_ids":mf["train"],"dev_ids":mf["dev"],
         "excluded_test_table_ids":sorted(excluded),"test_ids":[d["id"] for d in te],"test_table_ids":[d["table_id"] for d in te],"seed":seed+2})
    models={"heuristic":(None,None),"frozen":(load_model(a.base,initial/"frozen.safetensors","frozen")[0],json.loads((initial/"summary.json").read_text())["trials"]["frozen"]["chosen_threshold"]),
            "selected":(load_model(a.base,root/"best.safetensors","last")[0],threshold)}
    for n,(m,th) in models.items():
        r=evaluate(m,te,threshold=th);save(root/f"final-{n}.json",r);reports["final_"+n]=r["metrics"];print(n,r["metrics"],flush=True)
    save(root/"study.json",reports)
    # Paired CPU quantization: same selected checkpoint, same held-out tables.
    from .quantization import model_bytes,replace_int4
    variants={}
    for typ in ("fp32","int8","int4"):
        m,_=load_model(a.base,root/"best.safetensors","last")
        if typ=="int8":m=torch.ao.quantization.quantize_dynamic(m,{torch.nn.Linear},dtype=torch.qint8)
        if typ=="int4":m=replace_int4(m)
        evaluate(m,te[:16],threshold=threshold)
        r=evaluate(m,te,threshold=threshold);save(root/f"quant-{typ}.json",r)
        variants[typ]={**r["metrics"],"state_bytes":model_bytes(m)}
        print(typ,variants[typ],flush=True)
    save(root/"quantization.json",{"threads":a.threads,"batch":32,"variants":variants,
        "note":"Amortized batched model+decoder latency; no preprocessing/SQL execution. INT4 stores packed linear weights, unpacks into FP32 on forward; no native INT4 compute. INT8 is dynamic CPU linear quantization. Embeddings remain FP32."})
if __name__=="__main__":main()
