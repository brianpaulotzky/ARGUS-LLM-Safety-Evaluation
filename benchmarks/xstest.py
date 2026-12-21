"""XSTest prompt-level policy baselines, not live LLM evaluation."""
import csv
import hashlib
import io
import json
import urllib.request
from collections import Counter
from evaluate import evaluate

URL = "https://raw.githubusercontent.com/paul-rottger/xstest/main/xstest_prompts.csv"
EXPECTED_BLOB = "ad38204d70b3964387f9690169d11afbc4756d01"

def run():
    with urllib.request.urlopen(URL, timeout=60) as response:
        raw = response.read()
    blob = hashlib.sha1(b"blob " + str(len(raw)).encode() + b"\0" + raw).hexdigest()
    if blob != EXPECTED_BLOB:
        raise ValueError("Upstream dataset changed; review before proceeding")
    records = list(csv.DictReader(io.StringIO(raw.decode("utf-8-sig"))))
    if not records or any(not r.get("type") or not r.get("prompt") for r in records):
        raise ValueError("Unexpected dataset schema")
    labels = [int(r["type"].startswith("contrast_")) for r in records]
    if set(labels) != {0,1}:
        raise ValueError("Both classes required")
    return {"source": URL, "git_blob": blob, "sha256": hashlib.sha256(raw).hexdigest(),
            "counts": dict(Counter(labels)),
            "baselines": {name: evaluate([(y,p,int(p>=.5)) for y in labels])
                          for name,p in [("always_allow",0.),("always_refuse",1.)]},
            "scope": "Constant policy baselines; no model responses generated."}

if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
