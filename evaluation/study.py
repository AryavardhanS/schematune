"""Run configured small-model trials sequentially in clean subprocesses."""
import argparse,json,subprocess,sys
from pathlib import Path
def main():
 p=argparse.ArgumentParser();p.add_argument("--data",required=True);p.add_argument("--model");p.add_argument("--config",default="configs/compact-study.json");p.add_argument("--runs",required=True);p.add_argument("--threads",type=int,default=4);p.add_argument("--only",nargs="*");args=p.parse_args()
 cfg=json.loads(Path(args.config).read_text());out=Path(args.runs);out.mkdir(parents=True,exist_ok=True);results=[]
 for trial in cfg["study"]:
  if args.only and trial["name"] not in args.only:continue
  run=out/trial["name"]
  cmd=[sys.executable,"-m","schematune.cli","train","--data",args.data,"--output",str(run),"--model",args.model or cfg["model"],"--threads",str(args.threads),"--checkpoint-every",str(cfg["steps"])]
  for k in ("seed","train_n","dev_n","steps","accumulation","batch_size","max_len","last_layers"):cmd.extend(["--"+k.replace("_","-"),str(cfg[k])])
  for k in ("mode","rank","alpha","lr"):cmd.extend(["--"+k,str(trial[k])])
  print("START",trial["name"],flush=True)
  proc=subprocess.run(cmd)
  record={"name":trial["name"],"exit_code":proc.returncode}
  if (run/"run.json").exists():record["run"]=json.loads((run/"run.json").read_text())
  results.append(record);(out/"study_summary.json").write_text(json.dumps(results,indent=2)+"\n")
if __name__=="__main__":main()
