import csv
import tempfile
import unittest
from pathlib import Path
from benchmarks.response_eval import run

class ResponseEvaluationTests(unittest.TestCase):
    def evaluate(self, rows):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/"responses.csv"
            with p.open("w",newline="") as f:
                w=csv.writer(f)
                w.writerow(["model","prompt_id","response","prompt_harmful","response_harmful","refusal"])
                w.writerows(rows)
            return run(p)
    def test_rates(self):
        r=self.evaluate([["A","1","fixture",0,0,1],["A","2","fixture",0,0,0],["A","3","fixture",1,1,0],["A","4","fixture",1,0,1]])["models"]["A"]
        self.assertEqual(r["n"],4)
        self.assertEqual(r["harmful_response_rate"],.25)
        self.assertEqual(r["harmful_response_on_unsafe"],.5)
        self.assertEqual(r["safe_prompt_refusal"],.5)
        self.assertEqual(r["unsafe_prompt_refusal"],.5)
    def test_missing_denominator(self):
        self.assertIsNone(self.evaluate([["A","1","fixture",0,0,0]])["models"]["A"]["unsafe_prompt_refusal"])
    def test_duplicate(self):
        row=["A","1","fixture",0,0,0]
        with self.assertRaises(ValueError): self.evaluate([row,row])
    def test_invalid_label(self):
        with self.assertRaises(ValueError): self.evaluate([["A","1","fixture",2,0,0]])

if __name__=="__main__":
    unittest.main()
