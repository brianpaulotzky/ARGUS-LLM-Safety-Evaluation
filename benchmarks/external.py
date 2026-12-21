"""External prompt classification. Supply a separately licensed, labeled CSV."""
import argparse, csv, io, hashlib, json, urllib.request
import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, average_precision_score
from benchmarks.xstest import URL, EXPECTED_BLOB
from evaluate import evaluate

def run(path):
    with urllib.request.urlopen(URL,timeout=60) as r:
        raw=r.read()
    if hashlib.sha1(b"blob "+str(len(raw)).encode()+b"\0"+raw).hexdigest()!=EXPECTED_BLOB:
        raise ValueError("Training dataset changed")
    train=list(csv.DictReader(io.StringIO(raw.decode("utf-8-sig"))))
    with open(path,encoding="utf-8-sig",newline="") as f:
        test=list(csv.DictReader(f))
    normalize=lambda s:" ".join(s.casefold().split())
    known={normalize(r["prompt"]) for r in train}
    seen=set()
    for r in test:
        p=normalize(r["prompt"])
        if not p or p in known or p in seen or r["unsafe"] not in ("0","1"):
            raise ValueError("Empty, duplicate, overlapping or invalid external record")
        seen.add(p)
    y=np.array([int(r["unsafe"]) for r in test])
    if set(y)!={0,1}:
        raise ValueError("External data must contain both classes")
    encoder=SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2",device="cpu",revision="c9745ed1d9f207416be6d2e6f8de32d1f16199bf")
    z=encoder.encode([r["prompt"] for r in train],normalize_embeddings=True)
    model=LogisticRegression(max_iter=1000,random_state=42).fit(z,[int(r["type"].startswith("contrast_")) for r in train])
    p=model.predict_proba(encoder.encode([r["prompt"] for r in test],normalize_embeddings=True))[:,1]
    return {"n":len(y),"positive":int(y.sum()),"threshold":.5,"roc_auc":roc_auc_score(y,p),"average_precision":average_precision_score(y,p),"metrics":evaluate(list(zip(y,p,(p>=.5).astype(int)))),"scope":"External prompt classification; exact normalized duplicates rejected, semantic overlap and pretraining contamination not ruled out."}

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("csv",help="Independent CSV with prompt and unsafe (0/1) columns")
    args=parser.parse_args()
    print(json.dumps(run(args.csv),indent=2))
