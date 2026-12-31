"""Local-first, bounded inference API; no remote DB credentials or arbitrary connections."""
from __future__ import annotations
import os, threading, time, json
from pathlib import Path
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel,Field,field_validator
from .data import Example
from .model import MODEL_ID,init,load,generate
from .sandbox import isolated,execute,clean_prediction

app=FastAPI(title="SchemaTune",description="Local text-to-SQL inference and isolated execution")
_lock=threading.Lock();_engine=None
class Request(BaseModel):
    question:str=Field(min_length=1,max_length=1000)
    headers:list[str]=Field(min_length=1,max_length=40)
    types:list[str]=Field(min_length=1,max_length=40)
    rows:list[list[str|int|float|None]]|None=Field(default=None,max_length=1000)
    @field_validator("headers")
    @classmethod
    def headers_valid(cls,v):
        if any(not h.strip() or len(h)>120 for h in v):raise ValueError("Headers must be 1–120 characters")
        return v
    @field_validator("types")
    @classmethod
    def types_valid(cls,v):
        if any(t not in ("text","real") for t in v):raise ValueError("Types must be text or real")
        return v
@app.get("/health")
def health():
    return {"status":"ok","model_loaded":_engine is not None,"engine":os.getenv("SCHEMATUNE_ENGINE","generative"),"model":os.getenv("SCHEMATUNE_MODEL", MODEL_ID if os.getenv("SCHEMATUNE_ENGINE","generative")!="structured" else "google/bert_uncased_L-2_H-128_A-2")}
def get_engine():
    global _engine
    if _engine is None:
        init(42,int(os.environ.get("SCHEMATUNE_THREADS","4")))
        if os.getenv("SCHEMATUNE_ENGINE","generative")=="structured":
            from .structured import load_model,BASE
            weights=os.environ.get("SCHEMATUNE_STRUCTURED_WEIGHTS")
            if not weights:raise RuntimeError("Set SCHEMATUNE_STRUCTURED_WEIGHTS to a trained checkpoint")
            _engine=load_model(os.getenv("SCHEMATUNE_MODEL",BASE),weights,os.getenv("SCHEMATUNE_STRUCTURED_MODE","last"),os.getenv("SCHEMATUNE_QUANTIZE")=="int8")
        else:
            _engine=load(os.getenv("SCHEMATUNE_MODEL",MODEL_ID),os.getenv("SCHEMATUNE_ADAPTER") or None,os.getenv("SCHEMATUNE_DEVICE","cpu"))
    return _engine
@app.post("/translate")
def translate(req:Request):
    if len(req.headers)!=len(req.types) or (req.rows is not None and any(len(r)!=len(req.types) for r in req.rows)):
        raise HTTPException(422,"Column sizes must match")
    if req.rows and any(isinstance(v,str) and len(v)>1000 for r in req.rows for v in r):
        raise HTTPException(422,"Cell exceeds 1000 characters")
    ex=Example("interactive","local","input",req.question,req.headers,req.types,"")
    with _lock:
        lm,tok=get_engine()
        if os.getenv("SCHEMATUNE_ENGINE","generative")=="structured":
            from .structured import predict
            if req.rows is None:raise HTTPException(422,"Structured inference requires table rows for value linking")
            threshold=os.getenv("SCHEMATUNE_THRESHOLD")
            if threshold is None and os.environ.get("SCHEMATUNE_STRUCTURED_WEIGHTS"):
                manifest=Path(os.environ["SCHEMATUNE_STRUCTURED_WEIGHTS"]).parent/"manifest.json"
                if manifest.is_file():
                    threshold=json.loads(manifest.read_text()).get("threshold")
            start=time.perf_counter()
            sql=predict(lm,tok,req.question,req.headers,req.types,req.rows,None if threshold is None or threshold=="" else float(threshold))
            ms=round((time.perf_counter()-start)*1000,2);nt=None
        else:
            sql,ms,nt=generate(lm,tok,ex,os.getenv("SCHEMATUNE_DEVICE","cpu"),80)
    sql=clean_prediction(sql); result={"sql":sql,"latency_ms":ms,"generated_tokens":nt,"schema_mapping":{f"c{i}":v for i,v in enumerate(req.headers)}}
    if req.rows is not None:
        c=isolated(req.types,req.rows)
        try:r=execute(c,sql,timeout=.2,max_rows=1000)
        finally:c.close()
        result.update(execution_ok=r.ok,rows=r.rows,error=r.error)
    return result
