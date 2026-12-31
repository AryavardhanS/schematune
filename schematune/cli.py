"""Command-line workflow."""
import argparse,json
from .data import download,manifest
from .train import Config,run as train
from .evaluate import run as evaluate,compare
from .model import MODEL_ID

def main(argv=None):
    p=argparse.ArgumentParser(prog="schematune"); s=p.add_subparsers(dest="cmd",required=True)
    d=s.add_parser("download");d.add_argument("--data",required=True);d.add_argument("--archive")
    m=s.add_parser("manifest");m.add_argument("--data",required=True)
    t=s.add_parser("train");t.add_argument("--data",required=True);t.add_argument("--output",required=True);t.add_argument("--model",default=MODEL_ID)
    for k,v in {"rank":8,"alpha":16,"last-layers":4,"train-n":64,"dev-n":8,"steps":16,"accumulation":4,"batch-size":1,"max-len":256,"seed":42,"threads":6,"checkpoint-every":8}.items():t.add_argument("--"+k,type=int,default=v)
    for k,v in {"lr":.0005,"dropout":0.,"weight-decay":.01,"warmup":.1}.items():t.add_argument("--"+k,type=float,default=v)
    t.add_argument("--device",default="cpu");t.add_argument("--dtype",default="float32");t.add_argument("--mode",choices=["lora","full"],default="lora");t.add_argument("--no-tracking",action="store_true");t.add_argument("--resume",action="store_true")
    e=s.add_parser("evaluate");e.add_argument("--data",required=True);e.add_argument("--output",required=True);e.add_argument("--model",default=MODEL_ID);e.add_argument("--adapter")
    e.add_argument("--split",choices=["train","dev","test"],default="test")
    for k,v in {"limit":12,"seed":123,"threads":6,"max-new-tokens":56}.items():e.add_argument("--"+k,type=int,default=v)
    e.add_argument("--device",default="cpu");e.add_argument("--dtype",default="float32");e.add_argument("--few-shot",action="store_true");e.add_argument("--resume",action="store_true")
    c=s.add_parser("compare");c.add_argument("paths",nargs="+")
    args=vars(p.parse_args(argv));cmd=args.pop("cmd")
    if cmd=="download":result={"data":str(download(args["data"],args["archive"]))}
    elif cmd=="manifest":result=manifest(args["data"])
    elif cmd=="train":
        args["tracking"]=not args.pop("no_tracking");result=train(Config(**args))
    elif cmd=="evaluate":result=evaluate(**args)
    else:result=compare(args["paths"])
    print(json.dumps(result if cmd!="evaluate" else result["metrics"],indent=2))
if __name__=="__main__":main()
