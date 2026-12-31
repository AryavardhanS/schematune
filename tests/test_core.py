import json,tempfile,unittest,sqlite3
from pathlib import Path
from schematune.data import Example,render_gold,literal,sample,messages
from schematune.sandbox import isolated,execute,clean_prediction,equal,sql_key,diagnose
from schematune.evaluate import summarize,compare

class DataTests(unittest.TestCase):
    def test_aggregate(self):self.assertEqual(render_gold({"sel":1,"agg":1,"conds":[[0,0,"O'Connor"]]},2),"SELECT MAX(c1) FROM data WHERE c0 = 'O''Connor';")
    def test_nonfinite(self):
        with self.assertRaises(ValueError):literal(float("nan"))
    def test_numeric_normalization(self):self.assertIn("1000.0",render_gold({"sel":1,"agg":0,"conds":[[1,1,"1,000"]]},2,["text","real"]))
    def test_unknown_op(self):
        with self.assertRaises(ValueError):render_gold({"sel":0,"agg":0,"conds":[[0,3,"x"]]},1)
    def test_sample_unique_deterministic(self):
        rows=[Example(str(i),"train",str(i//2),"q",["name"],["text"],"SELECT c0 FROM data;") for i in range(12)]
        a=sample(rows,5,42);self.assertEqual(a,sample(rows,5,42));self.assertEqual(len({r.table_id for r in a}),5)
    def test_prompt_no_gold(self):
        ex=Example("1","test","x","Which player?",["Player","Points"],["text","real"],"SELECT SECRET FROM data;")
        self.assertNotIn("SECRET",json.dumps(messages(ex)));self.assertIn("c1 (REAL)",json.dumps(messages(ex)))
    def test_fewshot(self):
        ex=Example("1","test","x","Which player?",["Player"],["text"],"gold")
        self.assertEqual(len(messages(ex,True)),6)

class SQLTests(unittest.TestCase):
    def setUp(self):self.c=isolated(["text","real"],[("Tigers",2),("lions",3),("TIGERS",2)])
    def tearDown(self):self.c.close()
    def test_select(self):self.assertEqual(execute(self.c,"SELECT SUM(c1) FROM data WHERE c0 = 'tigers'").rows,[(4.0,)])
    def test_reject_write(self):self.assertFalse(execute(self.c,"DELETE FROM data").ok)
    def test_reject_multiple(self):self.assertFalse(execute(self.c,"SELECT c0 FROM data; DROP TABLE data").ok)
    def test_reject_metadata(self):self.assertFalse(execute(self.c,"SELECT * FROM sqlite_master").ok)
    def test_reject_readfile(self):self.assertFalse(execute(self.c,"SELECT readfile('/etc/passwd')").ok)
    def test_reject_extension(self):self.assertFalse(execute(self.c,"SELECT load_extension('foo')").ok)
    def test_row_limit(self):self.assertFalse(execute(self.c,"SELECT c0 FROM data",max_rows=2).ok)
    def test_fenced(self):self.assertEqual(clean_prediction("```sql\nSELECT c0 FROM data;\n```"),"SELECT c0 FROM data;")
    def test_explanation(self):self.assertFalse(execute(self.c,"Here is SQL: SELECT c0 FROM data").ok)
    def test_duplicates(self):
        a=execute(self.c,"SELECT c1 FROM data");b=execute(self.c,"SELECT DISTINCT c1 FROM data")
        self.assertFalse(equal(a,b))
    def test_order_independent(self):
        a=execute(self.c,"SELECT c1 FROM data ORDER BY c1");b=execute(self.c,"SELECT c1 FROM data ORDER BY c1 DESC")
        self.assertTrue(equal(a,b))
    def test_empty_diagnostic(self):
        a=execute(self.c,"SELECT c1 FROM data WHERE c1=99");self.assertEqual(diagnose(a,a),"correct_empty_result")
    def test_string_case(self):self.assertNotEqual(sql_key("SELECT 'ABC'"),sql_key("select 'abc'"))
    def test_sql_whitespace(self):self.assertEqual(sql_key(" SELECT  c1 FROM data;"),"select c1 from data")
class EvalTests(unittest.TestCase):
    def test_excludes_gold_error(self):
        r={"gold_ok":True,"prediction_ok":True,"execution_correct":True,"sql_match":False,"gold_row_count":1,"generation_ms":4,"generated_tokens":5,"diagnosis":"correct"}
        bad={**r,"gold_ok":False,"execution_correct":False,"diagnosis":"gold_execution_error"}
        m=summarize([r,bad]);self.assertEqual(m["execution_accuracy"],1);self.assertEqual(m["gold_errors"],1)
    def test_comparison_rejects_mismatch(self):
        with tempfile.TemporaryDirectory() as t:
            paths=[]
            for i in range(2):
                p=Path(t)/f"{i}.json";p.write_text(json.dumps({"complete":True,"signature":{"split":"test","seed":42,"ids":[str(i)],"model":"m","max_new_tokens":50,"dtype":"float32"},"metrics":{}}));paths.append(p)
            with self.assertRaises(ValueError):compare(paths)
if __name__=="__main__":unittest.main()
