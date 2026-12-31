"""Re-evaluate paired held-out cases with FP32/INT8/packed INT4 CPU inference."""
from __future__ import annotations
import argparse, json, time, resource
from pathlib import Path
from .structured import load_model, dataset, evaluate, save, BASE
from .quantization import replace_int4, model_bytes

def main():
    import torch
    p=argparse.ArgumentParser()
    p.add_argument("--base",default=BASE);p.add_argument("--data",required=True);p.add_argument("--runs",required=True)
    p.add_argument("--mode",choices=["last","frozen"],default="last");p.add_argument("--threads",type=int,default=6)
    a=p.parse_args();torch.set_num_threads(a.threads);torch.set_num_interop_threads(1)
    runs=Path(a.runs);summary=json.loads((runs/"summary.json").read_text())
    cfg=summary["config"]; threshold=summary["trials"][a.mode]["chosen_threshold"]
    m,tok=load_model(a.base,runs/f"{a.mode}.safetensors",a.mode)
    ds=dataset(a.data,"test",cfg["test_n"],cfg["seed"]+2,tok)
    assert [x["id"] for x in ds]==json.loads((runs/"sample_manifest.json").read_text())["test"]
    variants={}
    for typ in ("fp32","int8","int4"):
        m,tok=load_model(a.base,runs/f"{a.mode}.safetensors",a.mode)
        if typ=="int8":m=torch.ao.quantization.quantize_dynamic(m,{torch.nn.Linear},dtype=torch.qint8)
        if typ=="int4":m=replace_int4(m)
        # warmup, excluded from timed benchmark
        evaluate(m,ds[:16],threshold=threshold)
        result=evaluate(m,ds,threshold=threshold);save(runs/f"quant-{typ}.json",result)
        variants[typ]={**result["metrics"],"serialized_state_bytes":model_bytes(m),
                       "storage_note":"packed 4-bit linear weights; FP32 computation" if typ=="int4" else ("dynamic quantized linear kernels; embeddings FP32" if typ=="int8" else "FP32")}
        print(typ,variants[typ],flush=True)
        del m
    save(runs/"quantization.json",{"model":a.mode,"threads":a.threads,"variants":variants,"note":"Batch-32 amortized forward and decoding latency; preprocessing excluded; warmup excluded. Process RSS not compared."})
if __name__=="__main__":main()
