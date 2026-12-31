"""Read-only isolated SQLite evaluator (not a general SQL service)."""
from __future__ import annotations
import sqlite3, re, math, time
from collections import Counter
from dataclasses import dataclass
from typing import Any

ALLOWED_FUNCTIONS={"count","sum","avg","max","min","lower","upper","trim","length","round","abs","coalesce","ifnull","nullif","like","substr","replace","total","cast"}
@dataclass
class Execution:
    ok:bool
    rows:list
    error:str|None=None
    latency_ms:float=0

def clean_prediction(s):
    s=s.strip()
    # Accept explicitly delimited model answer, but never silently extract arbitrary embedded SQL.
    match=re.fullmatch(r"```(?:sql)?\s*(.*?)\s*```",s,flags=re.I|re.S)
    if match:s=match.group(1).strip()
    return s

def isolated(types,rows):
    if not 1<=len(types)<=100:raise ValueError("Column count out of bounds")
    c=sqlite3.connect(":memory:")
    cols=", ".join(f"c{i} "+("REAL" if typ=="real" else "TEXT COLLATE NOCASE") for i,typ in enumerate(types))
    c.execute("CREATE TABLE data ("+cols+")")
    c.executemany("INSERT INTO data VALUES ("+",".join("?" for _ in types)+")",rows)
    c.commit()
    c.execute("PRAGMA query_only=ON")
    def authorize(action,a,b,db,trigger):
        if action==sqlite3.SQLITE_SELECT:return sqlite3.SQLITE_OK
        if action==sqlite3.SQLITE_READ and a=="data" and db=="main":return sqlite3.SQLITE_OK
        if action==sqlite3.SQLITE_FUNCTION and (b or a or "").lower() in ALLOWED_FUNCTIONS:return sqlite3.SQLITE_OK
        return sqlite3.SQLITE_DENY
    c.set_authorizer(authorize)
    return c

def execute(conn, sql, timeout=.2, max_rows=10000):
    t=time.monotonic(); sql=clean_prediction(sql)
    if not re.match(r"^SELECT\b",sql,re.I) or len(sql)>8000:
        return Execution(False,[],"Expected a single bounded SELECT statement")
    conn.set_progress_handler(lambda:int(time.monotonic()-t>timeout),500)
    try:
        cur=conn.execute(sql)
        rows=cur.fetchmany(max_rows+1)
        if len(rows)>max_rows: return Execution(False,[],"Result row limit exceeded")
        return Execution(True,rows,None,round((time.monotonic()-t)*1000,4))
    except sqlite3.Error as e:
        return Execution(False,[],str(e),round((time.monotonic()-t)*1000,4))
    finally:conn.set_progress_handler(None,0)

def normalize(v):
    if v is None:return ("null",None)
    if isinstance(v,(int,float)):
        # Round to six decimals to tolerate harmless floating-point differences.
        return ("num",round(float(v),6)) if math.isfinite(v) else ("num",str(v))
    return ("text",str(v).strip().casefold())

def canonical(rows):
    return Counter(tuple(normalize(v) for v in r) for r in rows)

def equal(a,b):
    return a.ok and b.ok and canonical(a.rows)==canonical(b.rows)

def sql_key(s):
    # Only normalize insignificant whitespace/case outside string literals.
    chunks=re.split(r"('(?:''|[^'])*')",clean_prediction(s).rstrip(";").strip())
    return "".join(piece if i%2 else re.sub(r"\s+"," ",piece).lower() for i,piece in enumerate(chunks)).strip()

def diagnose(pred,gold):
    if not gold.ok:return "gold_execution_error"
    if not pred.ok:return "invalid_or_unsafe_sql"
    if equal(pred,gold):return "correct_empty_result" if not gold.rows else "correct"
    if not pred.rows:return "incorrect_empty_result"
    return "result_mismatch"
