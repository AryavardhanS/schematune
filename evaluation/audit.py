"""Execution audit on public WikiSQL annotations; no model inference."""
import argparse,json
from schematune.data import load_split,sample,table_rows
from schematune.sandbox import isolated,execute
def main():
 p=argparse.ArgumentParser();p.add_argument("--data",required=True);p.add_argument("--limit",type=int,default=64);p.add_argument("--output",required=True);a=p.parse_args();out={}
 for s in ("train","dev","test"):
  examples=sample(load_split(a.data,s),a.limit,317);fail=[];empty=0
  for ex in examples:
   c=isolated(ex.types,table_rows(a.data,ex));r=execute(c,ex.sql);c.close()
   if not r.ok:fail.append({"id":ex.id,"error":r.error})
   elif not r.rows:empty+=1
  out[s]={"attempted":len(examples),"executed":len(examples)-len(fail),"empty_gold":empty,"failures":fail}
 with open(a.output,"w") as f:json.dump(out,f,indent=2)
 print(json.dumps(out,indent=2))
if __name__=="__main__":main()
