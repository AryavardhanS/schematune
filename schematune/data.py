"""Pinned WikiSQL extraction, deterministic split sampling and schema serialization."""
from __future__ import annotations
import hashlib, json, random, sqlite3, tarfile, urllib.request
from collections import Counter
from dataclasses import dataclass, asdict
from pathlib import Path

URL = "https://raw.githubusercontent.com/salesforce/WikiSQL/master/data.tar.bz2"
SHA256 = "755c728ab188e364575705c8641f3fafd86fb089cb8b08e8c03f01832aae0881"
SPLITS = ("train", "dev", "test")
AGGS = ("", "MAX", "MIN", "COUNT", "SUM", "AVG")
OPS = ("=", ">", "<", None)

def sha(path):
    d=hashlib.sha256()
    with open(path,"rb") as f:
        for chunk in iter(lambda:f.read(1<<20),b""):
            d.update(chunk)
    return d.hexdigest()

def download(root, archive=None):
    root=Path(root);root.mkdir(parents=True,exist_ok=True)
    archive=Path(archive) if archive else root/"wikisql.tar.bz2"
    if not archive.exists():
        temp=archive.with_suffix(".part")
        with urllib.request.urlopen(URL,timeout=120) as r, open(temp,"wb") as f:
            while data:=r.read(1<<20): f.write(data)
        if sha(temp)!=SHA256: raise ValueError("Unexpected dataset checksum")
        temp.replace(archive)
    if sha(archive)!=SHA256: raise ValueError("Unexpected dataset checksum")
    keep={f"data/{s}{suffix}" for s in SPLITS for suffix in (".jsonl",".tables.jsonl",".db")}
    with tarfile.open(archive,"r:bz2") as tar:
        for member in tar:
            if member.name in keep and member.isfile():
                dest=root/Path(member.name).name
                with tar.extractfile(member) as src, dest.open("wb") as dst:
                    while chunk:=src.read(1<<20): dst.write(chunk)
    if not all((root/Path(n).name).is_file() for n in keep):raise ValueError("Missing split files")
    return root

def iter_jsonl(path):
    with Path(path).open(encoding="utf-8") as f:
        for line in f:
            if line.strip():yield json.loads(line)

def literal(v):
    if isinstance(v,bool): return "1" if v else "0"
    if isinstance(v,(int,float)): 
        if not __import__("math").isfinite(v):raise ValueError("non-finite literal")
        return repr(v)
    if not isinstance(v,str):raise ValueError("Unsupported SQL literal")
    return "'"+v.replace("'","''")+"'"

def render_gold(q, ncolumns, types=None):
    idx=int(q["sel"]); agg=AGGS[int(q["agg"])]
    if not 0<=idx<ncolumns:raise ValueError("invalid selected column")
    target=f"c{idx}"; target=f"{agg}({target})" if agg else target
    cond=[]
    for col,op,val in q["conds"]:
        col=int(col); op=OPS[int(op)]
        if not 0<=col<ncolumns or op is None:raise ValueError("unsupported condition")
        if types and types[col]=="real" and isinstance(val,str):
            try:val=float(val.replace(",",""))
            except ValueError:pass
        cond.append(f"c{col} {op} {literal(val)}")
    return f"SELECT {target} FROM data"+(" WHERE "+" AND ".join(cond) if cond else "")+";"

@dataclass(frozen=True)
class Example:
    id:str; split:str; table_id:str; question:str; headers:list; types:list; sql:str

def load_split(root,split):
    if split not in SPLITS:raise ValueError("Unknown split")
    root=Path(root); tables={x["id"]:x for x in iter_jsonl(root/f"{split}.tables.jsonl")}
    rows=[]
    for i,r in enumerate(iter_jsonl(root/f"{split}.jsonl")):
        t=tables[r["table_id"]]
        try:sql=render_gold(r["sql"],len(t["header"]),t["types"])
        except (ValueError,IndexError,TypeError):continue
        rows.append(Example(f"{split}:{i}",split,r["table_id"],r["question"],t["header"],t["types"],sql))
    return rows

def sample(rows,n,seed,unique_tables=True):
    if n<=0:return list(rows)
    shuffled=list(rows);random.Random(seed).shuffle(shuffled)
    if not unique_tables:return shuffled[:n]
    out=[];seen=set()
    for r in shuffled:
        if r.table_id in seen:continue
        out.append(r);seen.add(r.table_id)
        if len(out)==n:break
    if len(out)<n:raise ValueError("Not enough unique tables")
    return out

def manifest(root):
    d={}
    table_ids={}
    for split in SPLITS:
        rows=load_split(root,split)
        table_ids[split]={r.table_id for r in rows}
        d[split]={"rows":len(rows),"tables":len(table_ids[split]),"questions_file_sha256":sha(Path(root)/f"{split}.jsonl")}
    overlaps={f"{a}_{b}":len(table_ids[a]&table_ids[b]) for i,a in enumerate(SPLITS) for b in SPLITS[i+1:]}
    return {"source":URL,"archive_sha256":SHA256,"splits":d,"table_id_overlap":overlaps}

def schema(ex):
    return "\n".join(f"c{i} ({'REAL' if t=='real' else 'TEXT'}): {json.dumps(h,ensure_ascii=False)}" for i,(h,t) in enumerate(zip(ex.headers,ex.types)))

SYSTEM="You translate questions into SQLite queries. Return one SELECT statement only. Use table data and the exact c0, c1, ... column identifiers. No markdown or explanation."
def messages(ex, few_shot=False):
    out=[{"role":"system","content":SYSTEM}]
    if few_shot:
        out.extend([{"role":"user","content":"Table data:\nc0 (TEXT): \"Team\"\nc1 (REAL): \"Points\"\nQuestion: How many points did Tigers score?"},
                    {"role":"assistant","content":"SELECT c1 FROM data WHERE c0 = 'Tigers';"},
                    {"role":"user","content":"Table data:\nc0 (TEXT): \"Country\"\nc1 (REAL): \"Population\"\nQuestion: What is the highest population?"},
                    {"role":"assistant","content":"SELECT MAX(c1) FROM data;"}])
    out.append({"role":"user","content":f"Table data:\n{schema(ex)}\nQuestion: {ex.question}"})
    return out

def table_rows(root, ex):
    """Read a single public source table; metadata never chooses an arbitrary SQL identifier."""
    name="table_"+ex.table_id.replace("-","_")
    if not name.replace("_","").isalnum():raise ValueError("Invalid table id")
    path=(Path(root)/f"{ex.split}.db").resolve()
    with sqlite3.connect(path.as_uri()+"?mode=ro",uri=True) as con:
        return con.execute(f'SELECT * FROM "{name}"').fetchall()
