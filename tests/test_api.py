"""HTTP contract tests; deterministic mocked generator isolates transport/sandbox."""
import os, unittest
from unittest.mock import patch
try:
    from fastapi.testclient import TestClient
    from schematune import api
except ImportError:
    TestClient=None

@unittest.skipIf(TestClient is None,"Install web/test extras")
class ApiContract(unittest.TestCase):
    def setUp(self):
        self.c=TestClient(api.app)
        self.body={"question":"Highest score?","headers":["Team","Score"],"types":["text","real"],"rows":[["Tigers",12],["Lions",18]]}
    def test_health(self):self.assertEqual(self.c.get("/health").status_code,200)
    def test_structured_sql(self):
        with patch.dict(os.environ,{"SCHEMATUNE_ENGINE":"structured"}),patch.object(api,"get_engine",return_value=(None,None)),patch("schematune.structured.predict",return_value="SELECT MAX(c1) FROM data;"):
            r=self.c.post("/translate",json=self.body)
        self.assertEqual(r.status_code,200);self.assertEqual(r.json()["rows"],[[18.0]])
    def test_reject_write(self):
        with patch.dict(os.environ,{"SCHEMATUNE_ENGINE":"generative"}),patch.object(api,"get_engine",return_value=(None,None)),patch.object(api,"generate",return_value=("DROP TABLE data;",1,4)):
            r=self.c.post("/translate",json=self.body)
        self.assertFalse(r.json()["execution_ok"])
    def test_bad_shape(self):self.assertEqual(self.c.post("/translate",json={**self.body,"headers":["Team"]}).status_code,422)
if __name__=="__main__":unittest.main()
