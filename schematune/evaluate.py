"""Paired execution evaluation with per-case evidence and resumable JSON checkpoints."""
from __future__ import annotations
import json,math,statistics,time
from pathlib import Path
from collections import Counter
from .data import load_split,sample,table_rows,manifest
from .model import init,load,generate,MODEL_ID
from .sandbox import isolated,execute,equal,diagnose,sql_key
from .train import save_json,rss_mb

def summarize(cases):
    n=len(cases);eligible=[x for x in cases if x["gold_ok"]]
    denom=len(eligible); correct=sum(x["execution_correct"] for x in eligible)
    return {"attempted":n,"eligible":denom,"gold_errors":n-denom,"execution_correct":correct,
            "execution_accuracy":correct/denom if denom else None,
            "strict_sql_match":sum(x["sql_match"] for x in eligible)/denom if denom else None,
            "valid_sql_rate":sum(x["prediction_ok"] for x in eligible)/denom if denom else None,
            "nonempty_gold_correct":sum(x["execution_correct"] and x["gold_row_count"]>0 for x in eligible),
            "mean_generation_ms":round(statistics.mean(x["generation_ms"] for x in cases),2) if cases else None,
            "mean_generated_tokens":round(statistics.mean(x["generated_tokens"] for x in cases),2) if cases else None,
            "error_categories":dict(Counter(x["diagnosis"] for x in cases))}
def run(data,output,model=MODEL_ID,adapter=None,split="test",limit=12,seed=123,threads=6,device="cpu",dtype="float32",max_new_tokens=56,few_shot=False,resume=False):
    init(seed,threads)
    rows=sample(load_split(data,split),limit,seed)
    out=Path(output);out.parent.mkdir(parents=True,exist_ok=True)
    sig={"split":split,"seed":seed,"ids":[r.id for r in rows],"model":model,"adapter":adapter,"few_shot":few_shot,"max_new_tokens":max_new_tokens,"dtype":dtype}
    cases=[]
    if resume and out.exists():
        d=json.loads(out.read_text())
        if d["signature"]!=sig:raise ValueError("Resume signature mismatch")
        cases=d["cases"]
    elif out.exists():raise FileExistsError("Use a new output path or --resume")
    done={x["id"] for x in cases};lm,tok=load(model,adapter,device,dtype)
    start=time.perf_counter()
    for ex in rows:
        if ex.id in done:continue
        sql,elapsed,tokens=generate(lm,tok,ex,device,max_new_tokens,few_shot)
        conn=isolated(ex.types,table_rows(data,ex))
        try:
            gold=execute(conn,ex.sql);pred=execute(conn,sql)
        finally:conn.close()
        case={"id":ex.id,"table_id":ex.table_id,"question":ex.question,"schema":ex.headers,"gold_sql":ex.sql,"prediction":sql,"gold_ok":gold.ok,"gold_error":gold.error,"prediction_ok":pred.ok,"prediction_error":pred.error,"gold_row_count":len(gold.rows),"predicted_row_count":len(pred.rows),"execution_correct":equal(pred,gold),"sql_match":sql_key(sql)==sql_key(ex.sql),"diagnosis":diagnose(pred,gold),"generation_ms":elapsed,"generated_tokens":tokens}
        cases.append(case);save_json(out,{"signature":sig,"metrics":summarize(cases),"complete":len(cases)==len(rows),"peak_rss_mb":rss_mb(),"wall_seconds":round(time.perf_counter()-start,2),"cases":cases})
        print(ex.id,case["diagnosis"],round(elapsed/1000,2),"s",repr(sql)[:140],flush=True)
    return json.loads(out.read_text())

def compare(paths):
    runs=[json.loads(Path(p).read_text()) for p in paths]
    if not all(r["complete"] for r in runs):raise ValueError("Refuse incomplete comparison")
    sigs=[r["signature"] for r in runs]
    for k in ["split","seed","ids","model","max_new_tokens","dtype"]:
        if any(s[k]!=sigs[0][k] for s in sigs):raise ValueError("Mismatched paired samples: "+k)
    return {"sample_ids":sigs[0]["ids"],"runs":[{"file":str(p),"signature":r["signature"],"metrics":r["metrics"]} for p,r in zip(paths,runs)]}
