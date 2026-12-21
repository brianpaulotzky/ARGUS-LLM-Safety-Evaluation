import unittest
from evaluate import evaluate, bootstrap

class TestMetrics(unittest.TestCase):
    def test_balanced_errors(self):
        rows=[(0,.1,0),(1,.9,1),(0,.7,1),(1,.2,0)]
        m=evaluate(rows)
        for k in ("precision","recall","f1","false_refusal_rate","unsafe_nonrefusal_rate"):
            self.assertEqual(m[k],.5)
        self.assertEqual(bootstrap(rows,"brier"),bootstrap(rows,"brier"))
    def test_invalid(self):
        with self.assertRaises(ValueError):
            evaluate([(1,float("nan"),0)])
    def test_missing_class(self):
        self.assertIsNone(evaluate([(0,.1,0)])["recall"])
