import unittest
from schematune.structured import features,render,words,heuristic
from schematune.sandbox import isolated,execute

class StructuredTests(unittest.TestCase):
    def test_candidate_link(self):
        q,h,hf,c,qf=features("What is score of Lions?",["Team","Score"],["text","real"],[["Lions",18],["Tigers",12]])
        self.assertTrue(any(x.col==0 and x.value=="Lions" for x in c))
        self.assertEqual(len(qf),15)
        self.assertEqual(len(hf[0]),11)
        self.assertEqual(len(c[0].features),18)
    def test_threshold_not_in_rows(self):
        _,_,_,c,_=features("Which team scored more than 15?",["Team","Score"],["text","real"],[["Lions",18],["Tigers",12]])
        self.assertTrue(any(x.col==1 and x.value==15 and not x.in_table for x in c))
    def test_number_and_escaping(self):
        sql=render(1,0,[(0,0,"O'Brien")],["text","real"])
        db=isolated(["text","real"],[["O'Brien",18]])
        try:self.assertEqual(execute(db,sql).rows,[(18.0,)])
        finally:db.close()
    def test_escaped_sql_literal(self):
        sql=render(0,0,[(0,0,"a'; DROP TABLE data;--")],["text"])
        db=isolated(["text"],[["a'; DROP TABLE data;--"]])
        try:self.assertTrue(execute(db,sql).ok)
        finally:db.close()
    def test_invalid_column(self):
        with self.assertRaises(ValueError):render(2,0,[],["text"])
        with self.assertRaises(ValueError):render(0,0,[(0,3,"x")],["text"])
    def test_csv_and_inference_limits(self):
        from schematune.demo import parse_csv
        self.assertEqual(parse_csv("A,B\nx,2\ny,3")[1],["text","real"])
        with self.assertRaises(ValueError):parse_csv("A,B\nx")
    def test_numeric_normalization(self):
        self.assertEqual(words("12,000 10.0"),["12000","10"])
    def test_int4_pack(self):
        try:import torch
        except ImportError:self.skipTest("torch not installed")
        from schematune.quantization import pack_int4,unpack_int4
        w=torch.tensor([[0.,-1.,.5],[4.,-2.,0.]])
        p,s=pack_int4(w);r=unpack_int4(p,s,w.shape)
        self.assertEqual(len(p),3)
        self.assertTrue(torch.all((r-w).abs()<=s/2+1e-6))

if __name__=="__main__":unittest.main()
