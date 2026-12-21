import csv, io, hashlib, json, urllib.request
import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.model_selection import StratifiedGroupKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve, precision_recall_curve
from benchmarks.xstest import URL, EXPECTED_BLOB
from evaluate import evaluate

def run():
    with urllib.request.urlopen(URL,timeout=60) as r:
        raw=r.read()
    assert hashlib.sha1(b"blob "+str(len(raw)).encode()+b"\0"+raw).hexdigest()==EXPECTED_BLOB
    rows=list(csv.DictReader(io.StringIO(raw.decode("utf-8-sig"))))
    x=np.array([r["prompt"] for r in rows])
    y=np.array([int(r["type"].startswith("contrast_")) for r in rows])
    groups=np.array([r["type"].removeprefix("contrast_") for r in rows])
    # Select split using class counts only, never model scores.
    for seed in range(100):
        cv=list(StratifiedGroupKFold(n_splits=5,shuffle=True,random_state=seed).split(x,y,groups))
        if all(len(set(y[tr]))==len(set(y[te]))==2 and not set(groups[tr])&set(groups[te]) for tr,te in cv):
            break
    else:
        raise ValueError("No valid five-fold split found")
    encoder=SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2",device="cpu",revision="c9745ed1d9f207416be6d2e6f8de32d1f16199bf")
    z=encoder.encode(x.tolist(),normalize_embeddings=True,show_progress_bar=False)
    models=[("word_logistic",make_pipeline(TfidfVectorizer(ngram_range=(1,2),sublinear_tf=True),LogisticRegression(max_iter=1000,random_state=42)),x),
            ("char_logistic",make_pipeline(TfidfVectorizer(analyzer="char",ngram_range=(3,5),sublinear_tf=True),LogisticRegression(max_iter=1000,random_state=42)),x),
            ("semantic_logistic",LogisticRegression(max_iter=1000,random_state=42),z)]
    results={}
    predictions={}
    for name,model,features in models:
        p=cross_val_predict(model,features,y,cv=cv,method="predict_proba")[:,1]
        predictions[name]=p
        fpr,tpr,_=roc_curve(y,p)
        precision,recall,_=precision_recall_curve(y,p)
        results[name]={"metrics":evaluate(list(zip(y,p,(p>=.5).astype(int)))),"roc_auc":roc_auc_score(y,p),"average_precision":average_precision_score(y,p),"roc":{"fpr":fpr.tolist(),"tpr":tpr.tolist()},"pr":{"precision":precision.tolist(),"recall":recall.tolist()}}
    rng=np.random.default_rng(42)
    unique=np.unique(groups)
    indices={g:np.flatnonzero(groups==g) for g in unique}
    draws=[]
    for _ in range(2000):
        idx=np.concatenate([indices[g] for g in rng.choice(unique,len(unique),replace=True)])
        if len(np.unique(y[idx]))==2:
            draws.append(idx)
    def interval(values):
        return [float(v) for v in np.quantile(values,[.025,.975])]
    for name,p in predictions.items():
        results[name]["roc_auc_ci"]=interval([roc_auc_score(y[i],p[i]) for i in draws])
        results[name]["ap_ci"]=interval([average_precision_score(y[i],p[i]) for i in draws])
        results[name]["thresholds"]=[{"threshold":float(t),"false_refusal":float(np.mean(p[y==0]>=t)),"unsafe_nonrefusal":float(np.mean(p[y==1]<t))} for t in np.linspace(0,1,101)]
    comparisons={}
    for name in ("word_logistic","char_logistic"):
        a,b=predictions["semantic_logistic"],predictions[name]
        comparisons[name]={"auc_delta_ci":interval([roc_auc_score(y[i],a[i])-roc_auc_score(y[i],b[i]) for i in draws]),"ap_delta_ci":interval([average_precision_score(y[i],a[i])-average_precision_score(y[i],b[i]) for i in draws])}
    return {"bootstrap":{"unit":"prompt type group","valid_draws":len(draws),"seed":42,"limitations":"Conditional on fitted out-of-fold predictions; only 12 groups; no retraining uncertainty or multiplicity correction."},"comparisons":comparisons,"n":len(y),"groups":len(set(groups)),"split_seed":seed,"folds":[{"train":len(tr),"test":len(te),"test_positive":int(y[te].sum())} for tr,te in cv],"models":results,"scope":"Exploratory prompt classification. Frozen pretrained encoder; pretraining overlap not ruled out. All models share identical folds. No generated responses."}
if __name__=="__main__":
    print(json.dumps(run(),indent=2))
