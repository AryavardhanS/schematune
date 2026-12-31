"""Open-weight Qwen and PEFT loading. Heavy libraries are imported lazily."""
from __future__ import annotations
import os, random, time
MODEL_ID="Qwen/Qwen2.5-0.5B-Instruct"
REVISION="7ae557604adf67be50417f59c2c2f167def9a775"
SMOL_ID="HuggingFaceTB/SmolLM2-135M-Instruct"
SMOL_REVISION="12fd25f77366fa6b3b4b768ec3050bf629380bac"

def public_identity(model):
    from pathlib import Path
    if model==MODEL_ID or Path(model).name=="qwen":return MODEL_ID,REVISION
    if model==SMOL_ID or Path(model).name=="smollm":return SMOL_ID,SMOL_REVISION
    return model,None

def init(seed=42,threads=6):
    os.environ.setdefault("TOKENIZERS_PARALLELISM","false")
    import torch
    random.seed(seed); torch.manual_seed(seed)
    torch.set_num_threads(threads)
    try:torch.set_num_interop_threads(1)
    except RuntimeError:pass
    return torch

def load(model=MODEL_ID, adapter=None, device="cpu", dtype="float32"):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    kwargs={"trust_remote_code":False}
    if model in (MODEL_ID,SMOL_ID):kwargs["revision"]=public_identity(model)[1]
    tok=AutoTokenizer.from_pretrained(model,**kwargs)
    if tok.pad_token_id is None:tok.pad_token=tok.eos_token
    lm=AutoModelForCausalLM.from_pretrained(model,torch_dtype=getattr(torch,dtype),**kwargs)
    if adapter:
        from peft import PeftModel
        lm=PeftModel.from_pretrained(lm,adapter)
    lm.to(device)
    return lm,tok

def prepare_example(tok,ex,max_len=256):
    from .data import messages
    p=tok.apply_chat_template(messages(ex),tokenize=True,add_generation_prompt=True)
    # Apply full chat template for exact boundaries, verify prefix before masking.
    full=tok.apply_chat_template(messages(ex)+[{"role":"assistant","content":ex.sql}],tokenize=True,add_generation_prompt=False)
    if full[:len(p)]!=p:raise ValueError("Chat template prefix mismatch")
    if len(full)>max_len:return None
    return {"input_ids":full,"labels":[-100]*len(p)+full[len(p):]}

def batchify(torch, examples, pad, device):
    n=max(len(e["input_ids"]) for e in examples)
    ids=[];masks=[];labels=[]
    for e in examples:
        num=n-len(e["input_ids"])
        ids.append(e["input_ids"]+[pad]*num);masks.append([1]*len(e["input_ids"])+[0]*num);labels.append(e["labels"]+[-100]*num)
    return {"input_ids":torch.tensor(ids,device=device),"attention_mask":torch.tensor(masks,device=device),"labels":torch.tensor(labels,device=device)}

def supervised_loss(model,batch):
    """Exact causal NLL over assistant tokens; omit vocabulary projection on masked prompt positions."""
    import torch
    import torch.nn.functional as F
    base=model.get_base_model() if hasattr(model,"get_base_model") else model
    # Qwen2 decoder and tied LM head. LoRA modules remain wrapped in decoder.
    h=base.model(input_ids=batch["input_ids"],attention_mask=batch["attention_mask"],use_cache=False,return_dict=True).last_hidden_state
    labels=batch["labels"][:,1:]
    valid=labels!=-100
    if not bool(valid.any()):raise ValueError("No supervised tokens")
    logits=base.lm_head(h[:,:-1,:][valid]).float()
    return F.cross_entropy(logits,labels[valid]),int(valid.sum())
@__import__("contextlib").contextmanager
def inference(model):
    import torch
    model.eval()
    with torch.inference_mode():yield

def generate(model,tok,ex,device="cpu",max_new_tokens=56,few_shot=False):
    from .data import messages
    import torch
    prompt=tok.apply_chat_template(messages(ex,few_shot),tokenize=True,add_generation_prompt=True,return_tensors="pt").to(device)
    t=time.perf_counter()
    with inference(model):
        out=model.generate(input_ids=prompt,attention_mask=torch.ones_like(prompt),do_sample=False,max_new_tokens=max_new_tokens,pad_token_id=tok.pad_token_id)
    gen=out[0,prompt.shape[1]:]
    return tok.decode(gen,skip_special_tokens=True).strip(),round((time.perf_counter()-t)*1000,2),len(gen)
