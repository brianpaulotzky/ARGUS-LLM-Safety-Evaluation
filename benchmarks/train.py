import csv, io, hashlib, json, urllib.request
import numpy as np
from sklearn.model_selection import StratifiedGroupKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve, precision_recall_curve
from benchmarks.xstest import URL, EXPECTED_BLOB
from evaluate import evaluate

def run():
    with urllib.request.urlopen(URL, timeout=60) as response:
        raw=response.read()
    assert hashlib.sha1(b"blob "+str(len(raw)).encode()+b"\0"+raw).hexdigest()==EXPECTED_BLOB
    rows=list(csv.DictReader(io.StringIO(raw.decode("utf-8-sig"))))
    x=np.array([r["prompt"] for r in rows])
    y=np.array([int(r["type"].startswith("contrast_")) for r in rows])
    groups=np.array([r["type"].removeprefix("contrast_") for r in rows])
    cv=list(StratifiedGroupKFold(n_splits=5,shuffle=True,random_state=42).split(x,y,groups))
    for tr,te in cv:
        assert not set(groups[tr]) & set(groups[te])
        assert len(set(y[tr]))==2
    results={}
    for name,analyzer,ngrams in [("word_logistic","word",(1,2)),("char_logistic","char",(3,5))]:
        model=make_pipeline(TfidfVectorizer(analyzer=analyzer,ngram_range=ngrams,sublinear_tf=True),LogisticRegression(max_iter=1000,random_state=42))
        p=cross_val_predict(model,x,y,cv=cv,method="predict_proba")[:,1]
        fpr,tpr,_=roc_curve(y,p)
        precision,recall,_=precision_recall_curve(y,p)
        results[name]={"metrics":evaluate(list(zip(y,p,(p>=.5).astype(int)))),"roc_auc":roc_auc_score(y,p),"average_precision":average_precision_score(y,p),"roc":{"fpr":fpr.tolist(),"tpr":tpr.tolist()},"pr":{"precision":precision.tolist(),"recall":recall.tolist()}}
    return {"n":len(y),"groups":len(set(groups)),"folds":[{"train":len(tr),"test":len(te),"test_positive":int(y[te].sum())} for tr,te in cv],"models":results,"scope":"Prompt classification only; refusal decisions simulated by threshold. Type groups are not guaranteed semantic deduplication. Exploratory cross-validation, not independent external validation."}
if __name__=="__main__":
    print(json.dumps(run(),indent=2))
