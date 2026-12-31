"""Schema-grounded text-to-SQL: BERT-Tiny partial fine-tuning, candidate linking and grammar rendering.

The encoder sees only question/schema; value candidates come from the supplied table
and question. No reference SQL is used to construct test-time inputs.
"""
from __future__ import annotations
import argparse, collections, functools, hashlib, json, math, random, re, time
from pathlib import Path
from dataclasses import dataclass
from .data import AGGS, OPS, literal, iter_jsonl, render_gold, table_rows, Example
from .sandbox import isolated, execute, equal, diagnose

BASE="google/bert_uncased_L-2_H-128_A-2"
REV="30b0a37ccaaa32f332884b96992754e246e48c5f"
MAX_COLS=40
MAX_CAND=72
MAX_TOK=192
STOP=set("the a an of to in at on and or is was were be are what which who how when where for by from with as it".split())
NUM=re.compile(r"(?<!\w)[+-]?\d[\d,]*(?:\.\d+)?(?!\w)")
WORD=re.compile(r"[+-]?\d[\d,]*(?:\.\d+)?|[^\W\d_]+",re.UNICODE)

def num(x):
    try:
        v=float(str(x).replace(",",""))
        return v if math.isfinite(v) else None
    except (TypeError,ValueError): return None

def words(x):
    return [str(num(t)).rstrip('0').rstrip('.') if re.fullmatch(r"[+-]?\d[\d,]*(?:\.\d+)?",t) and num(t) is not None else t.casefold() for t in WORD.findall(str(x))]

def key(x,typ):
    v=num(x)
    return ("n",round(v,7)) if typ=="real" and v is not None else ("s"," ".join(words(x)))

def phrase(words_, sub):
    n=len(sub)
    return [(i,i+n) for i in range(len(words_)-n+1) if n and words_[i:i+n]==sub]

def cues(q):
    s=" ".join(q)
    terms=[r"\b(highest|maximum|max|largest|greatest|most|longest|latest|biggest|top)\b",
           r"\b(lowest|minimum|min|smallest|least|shortest|earliest|fewest)\b",
           r"\b(how many|number of|count of|count the|total number)\b",
           r"\b(total|sum|combined|altogether)\b",
           r"\b(average|mean|on average)\b"]
    a=[float(bool(re.search(t,s))) for t in terms]
    gt=float(bool(re.search(r"\b(more than|greater than|higher than|over|above|after|exceed\w*|larger than)\b",s)))
    lt=float(bool(re.search(r"\b(less than|lower than|under|below|before|fewer than|smaller than)\b",s)))
    return a+[gt,lt]

@dataclass
class Candidate:
    col:int; value:object; start:int; end:int; in_table:bool; features:list

def features(question,headers,types,rows):
    if not headers or len(headers)!=len(types) or len(headers)>MAX_COLS:raise ValueError("Expected 1–40 columns")
    if any(len(r)!=len(headers) for r in rows):raise ValueError("Row/schema mismatch")
    q=words(question); q=q[:140] or ["?"]; qset=set(q)-STOP; qlen=max(1,len(q))
    # Discover values from the supplied table, not the target SQL or reference answers.
    raw={}
    for i,typ in enumerate(types):
        seen=set()
        for row in rows:
            val=row[i]
            if val is None:continue
            k=key(val,typ)
            if k in seen:continue
            seen.add(k)
            tokens=words(val)
            if not tokens or len(tokens)>24 or (len(tokens)==1 and tokens[0] in STOP):continue
            matches=phrase(q,tokens)
            if typ=="real" and num(val) is not None:
                n=num(val); matches+= [(j,j+1) for j,t in enumerate(q) if num(t) is not None and abs(num(t)-n)<1e-7]
            for a,b in matches:
                raw[(i,k,a,b)]=Candidate(i,val,a,b,True,[])
        # Numeric comparison thresholds need not already occur in the table.
        if typ=="real":
            for j,w in enumerate(q):
                n=num(w)
                if n is not None:
                    k=key(n,typ); raw.setdefault((i,k,j,j+1),Candidate(i,n,j,j+1,False,[]))
    cands=sorted(raw.values(),key=lambda x:(-(x.end-x.start),not x.in_table,x.start,x.col))[:MAX_CAND]
    multiplicities=collections.Counter((c.start,c.end) for c in cands)
    percol=collections.defaultdict(list)
    for c in cands:percol[c.col].append(c)
    hwords=[words(h) or ["?"] for h in headers]
    hf=[]
    for i,h in enumerate(hwords):
        ht=set(h)-STOP or set(h)
        hits=phrase(q,h); hits_non=[j for j,t in enumerate(q) if t in ht]
        overlap=len(ht&qset)/max(1,len(ht))
        pre=len(ht&set(q[:min(len(q),8)]))/max(1,len(ht))
        hf.append([overlap,pre,float(bool(hits)), min(hits_non,default=qlen)/qlen,
                   len(hits_non)/qlen,len(h)/10,float(types[i]=="real"),i/max(1,len(headers)-1),
                   min(len(percol[i]),8)/8,max([c.end-c.start for c in percol[i]]+[0])/12,
                   float(any(c.in_table for c in percol[i]))])
    for c in cands:
        h=set(hwords[c.col])-STOP
        around=q[max(0,c.start-6):min(len(q),c.end+3)]
        before=q[max(0,c.start-5):c.start]
        ac=cues(around)
        bc=cues(before)
        c.features=[(c.end-c.start)/12,c.start/qlen,c.end/qlen,float(c.in_table),
                    float(types[c.col]=="real"),1/multiplicities[c.start,c.end],
                    len(h&set(around))/max(1,len(h)),len(h&set(before))/max(1,len(h)),
                    float(bool(phrase(around,hwords[c.col]))),float(c.start>0 and q[c.start-1] in {"is","was","of","for","in","at","equals"}),
                    ac[-2],ac[-1],bc[-2],bc[-1],float(c.start==0),float(c.end==len(q)),
                    min(len(str(c.value)),80)/80,float(c.in_table and c.end-c.start>1)]
    qf=cues(q)+[min(len(q),50)/50,min(len(headers),20)/20,min(len(cands),20)/20,
                 min(len(multiplicities),10)/10,float(any(c.in_table for c in cands)),
                 float(any(t=="and" for t in q)),float(any(t=="or" for t in q)),
                 min(sum(x[2] for x in hf),5)/5]
    return q,hwords,hf,cands,qf

# All output branches choose a real schema identifier, finite literal and enumerated SQL operator.
def render(sel,agg,conditions,types):
    if not 0<=sel<len(types) or not 0<=agg<len(AGGS):raise ValueError("Invalid SELECT")
    target=f"c{sel}"
    if agg:target=f"{AGGS[agg]}({target})"
    clauses=[]
    for col,op,val in conditions:
        if not 0<=col<len(types) or not 0<=op<3:raise ValueError("Invalid condition")
        if types[col]=="real" and num(val) is not None:val=num(val)
        clauses.append(f"c{col} {OPS[op]} {literal(val)}")
    return f"SELECT {target} FROM data"+(" WHERE "+" AND ".join(clauses) if clauses else "")+";"

def pack(tokenizer, question, headers, types, rows, gold=None):
    q,hs,hf,cs,qf=features(question,headers,types,rows)
    ids=[tokenizer.cls_token_id]; qp=[]
    for w in q:
        qp.append(min(len(ids),MAX_TOK-1))
        ids.extend(tokenizer.encode(w,add_special_tokens=False)[:4] or [tokenizer.unk_token_id])
        if len(ids)>100:break
    if len(qp)<len(q):qp.extend([0]*(len(q)-len(qp)))
    ids.append(tokenizer.sep_token_id)
    hp=[]
    for h in hs:
        if len(ids)>=MAX_TOK-2:hp.append(0);continue
        hp.append(len(ids));ids.extend(tokenizer.encode(" ".join(h),add_special_tokens=False)[:7]);ids.append(tokenizer.sep_token_id)
    ids=ids[:MAX_TOK]
    d={"ids":ids,"hp":hp,"hf":hf,"cf":[c.features for c in cs],"cc":[c.col for c in cs],
       "cp":[qp[c.start] if c.start<len(qp) else 0 for c in cs],"qf":qf,"candidates":cs,"types":types}
    if gold is not None:
        cond={(int(i),key(v,types[int(i)])):int(o) for i,o,v in gold["conds"] if 0<=int(o)<3}
        labels=[cond.get((c.col,key(c.value,types[c.col])),-1) for c in cs]
        d.update(sel=int(gold["sel"]),agg=int(gold["agg"]),count=min(len(gold["conds"]),4),ops=labels,
                 covered=len(set((c.col,key(c.value,types[c.col])) for c,o in zip(cs,labels) if o>=0)),
                 gold_count=len(cond))
    return d

def collate(batch,torch):
    B=len(batch); L=max(len(d["ids"]) for d in batch); H=max(len(d["hp"]) for d in batch); C=max(1,max(len(d["cc"]) for d in batch))
    x={"ids":torch.zeros(B,L,dtype=torch.long),"mask":torch.zeros(B,L,dtype=torch.long),
       "hp":torch.zeros(B,H,dtype=torch.long),"hm":torch.zeros(B,H,dtype=torch.bool),"hf":torch.zeros(B,H,11),
       "cc":torch.zeros(B,C,dtype=torch.long),"cp":torch.zeros(B,C,dtype=torch.long),"cm":torch.zeros(B,C,dtype=torch.bool),
       "cf":torch.zeros(B,C,18),"qf":torch.tensor([d["qf"] for d in batch],dtype=torch.float32)}
    if "sel" in batch[0]:
        x.update(sel=torch.tensor([d["sel"] for d in batch]),agg=torch.tensor([d["agg"] for d in batch]),
                 count=torch.tensor([d["count"] for d in batch]),ops=torch.full((B,C),-1,dtype=torch.long))
    for i,d in enumerate(batch):
        n,h,c=len(d["ids"]),len(d["hp"]),len(d["cc"])
        x["ids"][i,:n]=torch.tensor(d["ids"]);x["mask"][i,:n]=1
        x["hp"][i,:h]=torch.tensor(d["hp"]);x["hm"][i,:h]=True;x["hf"][i,:h]=torch.tensor(d["hf"])
        if c:
            x["cc"][i,:c]=torch.tensor(d["cc"]);x["cp"][i,:c]=torch.tensor(d["cp"]);x["cm"][i,:c]=True;x["cf"][i,:c]=torch.tensor(d["cf"])
            if "ops" in x:x["ops"][i,:c]=torch.tensor(d["ops"])
    return x

def model_class():
    import torch
    from torch import nn
    from transformers import BertModel
    class StructuredSQL(nn.Module):
        def __init__(self,base=BASE,mode="last"):
            super().__init__()
            kwargs={"revision":REV} if base==BASE else {}
            self.encoder=BertModel.from_pretrained(base,add_pooling_layer=False,**kwargs)
            size=self.encoder.config.hidden_size
            self.encoder.requires_grad_(False)
            if mode=="last":self.encoder.encoder.layer[-1].requires_grad_(True)
            if mode not in ("last","frozen"):raise ValueError("Unsupported tuning mode")
            self.sel=nn.Sequential(nn.Linear(2*size+11,96),nn.ReLU(),nn.Dropout(.1),nn.Linear(96,1))
            self.agg=nn.Sequential(nn.Linear(size+15,64),nn.ReLU(),nn.Linear(64,6))
            self.count=nn.Sequential(nn.Linear(size+15,64),nn.ReLU(),nn.Linear(64,5))
            self.cond=nn.Sequential(nn.Linear(3*size+11+18,96),nn.ReLU(),nn.Dropout(.1),nn.Linear(96,4))
        def forward(self,x):
            h=self.encoder(input_ids=x["ids"],attention_mask=x["mask"]).last_hidden_state
            b=torch.arange(h.shape[0])[:,None]
            q=h[:,0];hc=h[b,x["hp"]];cc=hc[b,x["cc"]];ps=h[b,x["cp"]]
            s=self.sel(torch.cat([hc,q[:,None].expand(-1,hc.shape[1],-1),x["hf"]],-1)).squeeze(-1).masked_fill(~x["hm"],-1e4)
            z=torch.cat([q,x["qf"]],-1)
            c=self.cond(torch.cat([cc,ps,q[:,None].expand(-1,cc.shape[1],-1),x["hf"][b,x["cc"]],x["cf"]],-1))
            return s,self.agg(z),self.count(z),c
    return StructuredSQL

def losses(out,x,torch):
    import torch.nn.functional as F
    a,b,c,d=out
    l=F.cross_entropy(a,x["sel"])+F.cross_entropy(b,x["agg"])+F.cross_entropy(c,x["count"])
    if x["cm"].any():
        # Zero = not selected; 1–3 = equals/greater/less. Positive weight compensates candidate imbalance.
        l=l+F.cross_entropy(d[x["cm"]],(x["ops"]+1)[x["cm"]],weight=torch.tensor([1.,3.,3.,3.]))
    return l

def decode(d,select,agg,count,logits,threshold=None):
    import torch
    count=min(int(count),4); candidates=d["candidates"]
    if not candidates:return render(select,agg,[],d["types"])
    p=torch.softmax(logits[:len(candidates)],-1)
    scores=1-p[:,0]; order=scores.argsort(descending=True).tolist();chosen=[]; seen=set();spans=[]
    for i in order:
        c=candidates[i]; k=(c.col,key(c.value,d["types"][c.col]))
        if k in seen or any(c.start<e and c.end>a for a,e in spans):continue
        if threshold is not None and float(scores[i])<threshold:continue
        if len(chosen)>=count:break
        op=int(p[i,1:].argmax()); chosen.append((c.col,op,c.value));seen.add(k);spans.append((c.start,c.end))
    return render(select,agg,chosen,d["types"])

def heuristic(d):
    hf=d["hf"]; qf=d["qf"]; cands=d["candidates"]
    s=max(range(len(hf)),key=lambda i:2*hf[i][1]+hf[i][0]+hf[i][2]-.4*hf[i][3]-.45*hf[i][10])
    agg=next((i+1 for i,v in enumerate(qf[:5]) if v),0)
    if agg==4 and qf[2]:agg=3
    best=[];spans=[]
    for c in sorted(cands,key=lambda c:(c.in_table, c.end-c.start,c.features[6],c.col!=s),reverse=True):
        if not c.in_table or any(c.start<e and c.end>a for a,e in spans):continue
        if c.col==s and c.end-c.start==1 and c.features[6]==0:continue
        if len(best)>=3:break
        op=1 if c.features[12] else 2 if c.features[13] else 0
        best.append((c.col,op,c.value));spans.append((c.start,c.end))
    return render(s,agg,best,d["types"])

def dataset(data,split,n,seed,tokenizer,exclude_tables=()):
    root=Path(data)
    tables={t["id"]:t for t in iter_jsonl(root/f"{split}.tables.jsonl")}
    entries=list(enumerate(iter_jsonl(root/f"{split}.jsonl")));random.Random(seed).shuffle(entries)
    out=[];seen=set(exclude_tables)
    for i,r in entries:
        if r["table_id"] in seen:continue
        t=tables[r["table_id"]];g=r["sql"]
        if len(t["header"])>MAX_COLS or any(int(o)>2 for _,o,_ in g["conds"]):continue
        try:
            sql=render_gold(g,len(t["header"]),t["types"])
            d=pack(tokenizer,r["question"],t["header"],t["types"],t["rows"],g)
        except (ValueError,IndexError,TypeError):continue
        # Gold is retained separately for supervised loss and evaluation only.
        d.update(id=f"{split}:{i}",table_id=r["table_id"],question=r["question"],headers=t["header"],gold=sql,
                 rows=t["rows"], gold_struct=g)
        out.append(d);seen.add(r["table_id"])
        if len(out)==n:break
    if len(out)!=n:raise ValueError(f"Only {len(out)} eligible examples")
    return out

def save(path,obj):Path(path).write_text(json.dumps(obj,indent=2,ensure_ascii=False)+"\n")

def evaluate(model,ds,batch_size=32,threshold=None):
    import torch
    model.eval() if model is not None else None
    cases=[]; start=time.perf_counter()
    with torch.inference_mode():
        for l in range(0,len(ds),batch_size):
            batch=ds[l:l+batch_size]; now=time.perf_counter()
            if model is None:preds=[heuristic(d) for d in batch]
            else:
                a,b,c,v=model(collate(batch,torch))
                preds=[decode(d,int(a[i].argmax()),int(b[i].argmax()),int(c[i].argmax()),v[i],threshold) for i,d in enumerate(batch)]
            elapsed=(time.perf_counter()-now)*1000/len(batch)
            for d,p in zip(batch,preds):
                # Execute on the same SQLite source normalization as v0.1.
                conn=isolated(d["types"],d["rows"])
                try:g=execute(conn,d["gold"]);r=execute(conn,p)
                finally:conn.close()
                cases.append({"id":d["id"],"table_id":d["table_id"],"prediction":p,"gold_sql":d["gold"],
                              "valid":r.ok,"gold_ok":g.ok,"correct":equal(g,r),"diagnosis":diagnose(r,g),"latency_ms":round(elapsed,3),
                              "condition_candidate_coverage":[d["covered"],d["gold_count"]]})
    elig=[x for x in cases if x["gold_ok"]]
    num_correct=sum(x["correct"] for x in elig)
    return {"metrics":{"attempted":len(cases),"eligible":len(elig),"correct":num_correct,"execution_accuracy":num_correct/max(len(elig),1),
              "valid":sum(x["valid"] for x in elig),"valid_rate":sum(x["valid"] for x in elig)/max(len(elig),1),
              "mean_ms":sum(x["latency_ms"] for x in cases)/len(cases),"wall_seconds":round(time.perf_counter()-start,3),
              "errors":dict(collections.Counter(x["diagnosis"] for x in cases))},"cases":cases}

def tune(args):
    import torch
    from transformers import AutoTokenizer
    from safetensors.torch import save_file
    torch.set_num_threads(args.threads);torch.set_num_interop_threads(1);torch.manual_seed(args.seed);random.seed(args.seed)
    kwargs={"revision":REV} if args.base==BASE else {}
    tokenizer=AutoTokenizer.from_pretrained(args.base,**kwargs)
    # Precompute exact inputs once; all matched experiments get identical examples.
    t=time.perf_counter()
    tr=dataset(args.data,"train",args.train_n,args.seed,tokenizer)
    de=dataset(args.data,"dev",args.dev_n,args.seed+1,tokenizer)
    te=dataset(args.data,"test",args.test_n,args.seed+2,tokenizer)
    print(f"prepared {len(tr)}/{len(de)}/{len(te)} distinct tables in {time.perf_counter()-t:.1f}s",flush=True)
    out=Path(args.output);out.mkdir(parents=True,exist_ok=True)
    save(out/"sample_manifest.json",{"model":BASE,"revision":REV,"seed":args.seed,
        "train":[d["id"] for d in tr],"dev":[d["id"] for d in de],"test":[d["id"] for d in te]})
    base=evaluate(None,te);save(out/"heuristic.json",base);print("heuristic",base["metrics"],flush=True)
    summary={"config":{k:v for k,v in vars(args).items() if k not in ("base","data","output","command")},"base":BASE,"revision":REV,
             "heuristic":base["metrics"],"trials":{}}
    for mode in args.modes.split(","):
        torch.manual_seed(args.seed);rng=random.Random(args.seed)
        m=model_class()(args.base,mode)
        trainable=sum(p.numel() for p in m.parameters() if p.requires_grad); total=sum(p.numel() for p in m.parameters())
        params=[p for p in m.parameters() if p.requires_grad]
        opt=torch.optim.AdamW(params,lr=args.lr,weight_decay=.01)
        elapsed=time.perf_counter(); best=-1.;best_state=None;hist=[]
        for ep in range(args.epochs):
            m.train(); order=list(range(len(tr)));rng.shuffle(order);ls=0.
            for l in range(0,len(order),args.batch):
                x=collate([tr[i] for i in order[l:l+args.batch]],torch)
                opt.zero_grad(set_to_none=True); loss=losses(m(x),x,torch);loss.backward()
                torch.nn.utils.clip_grad_norm_(params,1.0);opt.step();ls+=float(loss.detach())*len(x["ids"])
            result=evaluate(m,de)["metrics"];hist.append({"epoch":ep+1,"train_loss":ls/len(tr),"dev":result})
            print(mode,"epoch",ep+1,hist[-1],flush=True)
            if result["execution_accuracy"]>best:
                best=result["execution_accuracy"];best_state={n:p.detach().cpu().contiguous().clone() for n,p in m.named_parameters() if p.requires_grad}
                save_file(best_state,str(out/f"{mode}.safetensors"))
        # Load best developmental checkpoint before untouched test evaluation.
        m.load_state_dict(best_state,strict=False)
        # Candidate threshold selected on development only, includes no-threshold default.
        thresholds=[None,.35,.5,.65]
        dev_scores=[(v,evaluate(m,de,threshold=v)["metrics"]["execution_accuracy"]) for v in thresholds]
        threshold=max(dev_scores,key=lambda x:x[1])[0]
        res=evaluate(m,te,threshold=threshold);save(out/f"{mode}.json",res)
        trial={"trainable":trainable,"total":total,"train_seconds":round(time.perf_counter()-elapsed,3),
               "history":hist,"dev_threshold_sweep":dev_scores,"chosen_threshold":threshold,"test":res["metrics"]}
        summary["trials"][mode]=trial;save(out/"summary.json",summary)
        print(mode,"test",res["metrics"],flush=True)
        del m
    return summary

def load_model(base=BASE,weights=None,mode="last",quantize=False):
    from transformers import AutoTokenizer
    from safetensors.torch import load_file
    kwargs={"revision":REV} if base==BASE else {}
    tok=AutoTokenizer.from_pretrained(base,**kwargs)
    m=model_class()(base,mode)
    if weights:
        state=load_file(str(weights));required={n for n,p in m.named_parameters() if p.requires_grad}
        if set(state)!=required:raise ValueError("Checkpoint keys do not match model mode")
        m.load_state_dict(state,strict=False)
    m.eval()
    if quantize:
        import torch
        m=torch.ao.quantization.quantize_dynamic(m,{torch.nn.Linear},dtype=torch.qint8)
    return m,tok

def predict(model,tok,question,headers,types,rows,threshold=None):
    import torch
    d=pack(tok,question,headers,types,rows)
    with torch.inference_mode():
        a,b,c,v=model(collate([d],torch))
        return decode(d,int(a[0].argmax()),int(b[0].argmax()),int(c[0].argmax()),v[0],threshold)

def main():
    p=argparse.ArgumentParser();sp=p.add_subparsers(dest="command",required=True)
    t=sp.add_parser("train");t.add_argument("--data",required=True);t.add_argument("--base",default=BASE);t.add_argument("--output",required=True)
    for k,v in {"train-n":5000,"dev-n":250,"test-n":500,"seed":2027,"threads":6,"batch":48,"epochs":3}.items(): t.add_argument("--"+k,type=int,default=v)
    t.add_argument("--modes",default="frozen,last");t.add_argument("--lr",type=float,default=.001)
    a=p.parse_args()
    if a.command=="train":tune(a)
if __name__=="__main__":main()
