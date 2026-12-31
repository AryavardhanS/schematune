"""Supervised PEFT/ full training with completion-only NLL and optimizer checkpoints."""
from __future__ import annotations
import json, math, os, random, resource, time
from pathlib import Path
from dataclasses import asdict,dataclass
from .data import load_split,sample
from .model import MODEL_ID, REVISION, init,load,prepare_example,batchify,supervised_loss,public_identity

@dataclass
class Config:
    data:str
    output:str
    model:str=MODEL_ID
    rank:int=8
    lr:float=0.0005
    alpha:int=16
    dropout:float=0.
    last_layers:int=4  # 0 = all layers. Limits CPU backward depth.
    target_modules:tuple=("q_proj","v_proj")
    train_n:int=64
    dev_n:int=8
    steps:int=16
    accumulation:int=4
    batch_size:int=1
    max_len:int=256
    seed:int=42
    threads:int=6
    device:str="cpu"
    dtype:str="float32"
    weight_decay:float=0.01
    warmup:float=0.1
    mode:str="lora"
    tracking:bool=True
    checkpoint_every:int=8
    resume:bool=False

def rss_mb():return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,2)
def save_json(p,obj):
    p=Path(p);tmp=p.with_suffix(p.suffix+".tmp");tmp.write_text(json.dumps(obj,indent=2)+"\n");tmp.replace(p)

class Tracking:
    def __init__(self,out,cfg):
        self.tb=None;self.ml=None;self.warnings=[]
        if not cfg.tracking:return
        try:
            from torch.utils.tensorboard import SummaryWriter
            self.tb=SummaryWriter(str(out/"tensorboard"))
        except Exception as e:self.warnings.append("TensorBoard unavailable: "+str(e))
        try:
            import mlflow
            mlflow.set_tracking_uri((out/"mlruns").resolve().as_uri())
            mlflow.set_experiment("schematune")
            mlflow.start_run(run_name=out.name)
            mlflow.log_params({k:str(v) for k,v in asdict(cfg).items()})
            self.ml=mlflow
        except Exception as e:self.warnings.append("MLflow unavailable: "+str(e))
    def log(self,step,metrics):
        for k,v in metrics.items():
            if self.tb:self.tb.add_scalar(k,v,step)
            if self.ml:self.ml.log_metric(k,v,step=step)
    def close(self):
        if self.tb:self.tb.close()
        if self.ml:self.ml.end_run()

def run(cfg:Config):
    if min(cfg.rank,cfg.steps,cfg.accumulation,cfg.batch_size,cfg.train_n,cfg.dev_n,cfg.threads)<=0:raise ValueError("positive training config required")
    if cfg.device=="cpu" and cfg.mode=="full" and "0.5B" in cfg.model:
        raise ValueError("Full Qwen-0.5B on CPU is not supported by this bounded profile; use a smaller Qwen-compatible model or GPU.")
    torch=init(cfg.seed,cfg.threads)
    from transformers import get_cosine_schedule_with_warmup
    from peft import LoraConfig,get_peft_model,PeftModel,TaskType
    out=Path(cfg.output);out.mkdir(parents=True,exist_ok=True)
    current=asdict(cfg);current.pop("resume")
    state_path=out/"trainer_state.pt"
    if not cfg.resume and (out/"run.json").exists():raise FileExistsError("Use a new output directory or --resume")
    if cfg.resume:
        prior=json.loads((out/"run.json").read_text())
        if prior["config"]!=json.loads(json.dumps(current)):raise ValueError("Resume config does not match")
        if not state_path.exists():raise FileNotFoundError("No optimizer checkpoint")
    t0=time.perf_counter()
    model,tok=load(cfg.model,device=cfg.device,dtype=cfg.dtype)
    base_count=sum(p.numel() for p in model.parameters())
    if cfg.mode=="full" and cfg.device=="cpu" and base_count>200_000_000:raise ValueError("CPU full-tuning parameter cap is 200M")
    if cfg.mode=="lora":
        modules=list(cfg.target_modules)
        if cfg.resume:
            model=PeftModel.from_pretrained(model,out/"adapter",is_trainable=True)
        else:
            opts=dict(r=cfg.rank,lora_alpha=cfg.alpha,lora_dropout=cfg.dropout,target_modules=modules,bias="none",task_type=TaskType.CAUSAL_LM)
            if cfg.last_layers:
                n=model.config.num_hidden_layers
                opts.update(layers_to_transform=list(range(max(0,n-cfg.last_layers),n)),layers_pattern="layers")
            model=get_peft_model(model,LoraConfig(**opts))
    elif cfg.mode=="full":
        if cfg.resume:raise ValueError("Full mode resume not implemented")
        for p in model.parameters():p.requires_grad_(True)
    else:raise ValueError("Unknown mode")
    trainable=[p for p in model.parameters() if p.requires_grad]
    ntrain=sum(p.numel() for p in trainable);total=sum(p.numel() for p in model.parameters())
    if not trainable:raise ValueError("No trainable parameters")
    print(f"BASE={base_count:,} TOTAL={total:,} TRAINABLE={ntrain:,} ({100*ntrain/total:.6f}%)",flush=True)
    train_rows=sample(load_split(cfg.data,"train"),cfg.train_n,cfg.seed)
    dev_rows=sample(load_split(cfg.data,"dev"),cfg.dev_n,cfg.seed+1)
    assert not {e.table_id for e in train_rows}&{e.table_id for e in dev_rows}
    def prep(rows):return [(ex.id,item) for ex in rows if (item:=prepare_example(tok,ex,cfg.max_len)) is not None]
    train=prep(train_rows);dev=prep(dev_rows)
    if not train or not dev:raise ValueError("No examples after length filtering")
    # Every optimizer gradient combines a fixed-size microbatch count. No truncation of target SQL.
    optimizer=torch.optim.AdamW(trainable,lr=cfg.lr,weight_decay=cfg.weight_decay)
    scheduler=get_cosine_schedule_with_warmup(optimizer,round(cfg.warmup*cfg.steps),cfg.steps)
    tracker=Tracking(out,cfg)
    model.config.use_cache=False
    def dev_loss():
        model.eval(); tot=0.;n=0
        with torch.inference_mode():
            for _,e in dev:
                l,k=supervised_loss(model,batchify(torch,[e],tok.pad_token_id,cfg.device))
                tot+=float(l)*k;n+=k
        return tot/n
    start=0;history=[]; tokens_seen=0; examples_seen=0
    if cfg.resume:
        state=torch.load(state_path,map_location=cfg.device,weights_only=True)
        optimizer.load_state_dict(state["optimizer"]);scheduler.load_state_dict(state["scheduler"]);torch.set_rng_state(state["rng"])
        start=state["step"];history=prior["history"][:start];tokens_seen=state["tokens_seen"];examples_seen=state["examples_seen"]
        initial=prior["initial_dev_loss"]
    else:
        initial=dev_loss()
    print(f"INITIAL_DEV_LOSS={initial:.5f} training_examples={len(train)} dev_examples={len(dev)}",flush=True)
    signature={"config":current,"base_model":cfg.model,"official_model_revision":public_identity(cfg.model)[1],"base_params":base_count,"parameters_with_adapters":total,"trainable_parameters":ntrain,"trainable_percent":100*ntrain/total,"train_ids":[x[0] for x in train],"dev_ids":[x[0] for x in dev],"skipped_train":len(train_rows)-len(train),"skipped_dev":len(dev_rows)-len(dev),"initial_dev_loss":initial,"history":history,"tracking_warnings":tracker.warnings}
    def persist(step,final=False):
        model.save_pretrained(out/("adapter" if cfg.mode=="lora" else "full_model"),safe_serialization=True)
        # Override local base directory in the standard adapter config with the public identity for portability.
        conf=out/"adapter"/"adapter_config.json"
        if conf.exists() and public_identity(cfg.model)[1]:
            d=json.loads(conf.read_text());d["base_model_name_or_path"],d["revision"]=public_identity(cfg.model);save_json(conf,d)
        save_json(out/"run.json",{**signature,"history":history,"completed_steps":step,"supervised_tokens_seen":tokens_seen,"examples_seen":examples_seen,"wall_seconds":round(time.perf_counter()-t0,3),"peak_rss_mb":rss_mb(),"complete":final})
        if cfg.mode=="lora":
            tmp=state_path.with_suffix(".tmp")
            torch.save({"optimizer":optimizer.state_dict(),"scheduler":scheduler.state_dict(),"rng":torch.get_rng_state(),"step":step,"tokens_seen":tokens_seen,"examples_seen":examples_seen},tmp);tmp.replace(state_path)
    model.train()
    for step in range(start,cfg.steps):
        tick=time.perf_counter();optimizer.zero_grad(set_to_none=True); loss_sum=0.; seen=0
        # Deterministically repeat shuffled epochs; offset is a function of step.
        for micro in range(cfg.accumulation):
            offset=(step*cfg.accumulation+micro)*cfg.batch_size
            items=[]
            for j in range(cfg.batch_size):
                i=(offset+j)%len(train);epoch=(offset+j)//len(train)
                perm=list(range(len(train)));random.Random(cfg.seed+epoch).shuffle(perm)
                items.append(train[perm[i]][1])
            batch=batchify(torch,items,tok.pad_token_id,cfg.device)
            loss,n=supervised_loss(model,batch)
            if not bool(torch.isfinite(loss)):raise FloatingPointError("Non-finite training loss")
            (loss/cfg.accumulation).backward();loss_sum+=float(loss.detach());seen+=n
            examples_seen+=len(items)
        norm=torch.nn.utils.clip_grad_norm_(trainable,1.0)
        optimizer.step();scheduler.step();tokens_seen+=seen
        row={"step":step+1,"train_loss":round(loss_sum/cfg.accumulation,6),"lr":optimizer.param_groups[0]["lr"],"grad_norm":float(norm),"step_seconds":round(time.perf_counter()-tick,3),"peak_rss_mb":rss_mb()}
        if (step+1)==cfg.steps or (step+1)%cfg.checkpoint_every==0:
            row["dev_loss"]=round(dev_loss(),6); model.train()
        history.append(row)
        tracker.log(step+1,{k:v for k,v in row.items() if k!="step"})
        print(json.dumps(row),flush=True)
        if (step+1)%cfg.checkpoint_every==0 or (step+1)==cfg.steps:persist(step+1,step+1==cfg.steps)
    tracker.close()
    return json.loads((out/"run.json").read_text())
