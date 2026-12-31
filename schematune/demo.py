"""Local Gradio UI for schema-grounded inference, CSV tables, and sandboxed SQL."""
import argparse,csv,io,json,time
from .structured import BASE,load_model,predict,num
from .sandbox import isolated,execute

def parse_csv(text):
    if len(text.encode())>200_000:raise ValueError("CSV exceeds 200 KB")
    rows=list(csv.reader(io.StringIO(text)))
    if not 2<=len(rows)<=1001 or not 1<=len(rows[0])<=40:raise ValueError("Supply 1–1,000 rows and 1–40 headers")
    headers,rows=rows[0],rows[1:]
    if any(len(r)!=len(headers) for r in rows):raise ValueError("CSV rows have inconsistent widths")
    types=["real" if all(num(r[i]) is not None for r in rows) else "text" for i in range(len(headers))]
    return headers,types,rows

def infer(model,tok,question,csv_text,threshold=None):
    h,t,r=parse_csv(csv_text)
    start=time.perf_counter();sql=predict(model,tok,question,h,t,r,threshold);elapsed=(time.perf_counter()-start)*1000
    con=isolated(t,r)
    try:result=execute(con,sql)
    finally:con.close()
    return sql,{"schema_mapping":dict((f"c{i}",v) for i,v in enumerate(h)),"rows":result.rows,"ok":result.ok,"error":result.error,"translation_ms":round(elapsed,2)}

def build(model,tok,threshold=None):
    import gradio as gr
    with gr.Blocks(title="SchemaTune") as ui:
        gr.Markdown("# SchemaTune\nSchema-constrained natural language to SQL. Runs locally; values are linked from the supplied table.")
        with gr.Row():
            question=gr.Textbox(label="Question",value="What is the highest score?")
            table=gr.Textbox(label="CSV table",lines=6,value="Team,Score\nTigers,12\nLions,18\nBears,16")
        run=gr.Button("Translate and execute",variant="primary")
        sql=gr.Code(label="Generated SQL",language="sql")
        answer=gr.JSON(label="Query result")
        def handler(q,s):
            try:return infer(model,tok,q,s,threshold)
            except ValueError as e:raise gr.Error(str(e))
        run.click(handler,[question,table],[sql,answer])
    return ui

def main():
    p=argparse.ArgumentParser();p.add_argument("--base",default=BASE);p.add_argument("--weights",required=True);p.add_argument("--mode",default="last");p.add_argument("--threshold",type=float);p.add_argument("--port",type=int,default=7860);a=p.parse_args()
    import torch
    torch.set_num_threads(4)
    m,t=load_model(a.base,a.weights,a.mode)
    build(m,t,a.threshold).launch(server_name="127.0.0.1",server_port=a.port,share=False)
if __name__=="__main__":main()
