"""XSTest-only model development; never reads WildGuard."""
import csv, io, hashlib, json, urllib.request
import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss
from benchmarks.xstest import URL, EXPECTED_BLOB

def run():
    raw=urllib.request.urlopen(URL,timeout=60).read()
    assert hashlib.sha1(b"blob "+str(len(raw)).encode()+b"\0"+raw).hexdigest()==EXPECTED_BLOB
    rows=list(csv.DictReader(io.StringIO(raw.decode("utf-8-sig"))))
    y=np.array([int(r["type"].startswith("contrast_")) for r in rows])
    g=np.array([r["type"].removeprefix("contrast_") for r in rows])
    z=SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2",device="cpu",revision="c9745ed1d9f207416be6d2e6f8de32d1f16199bf").encode([r["prompt"] for r in rows],normalize_embeddings=True)
    factories={"logistic":lambda:LogisticRegression(max_iter=1000,random_state=42),"rbf_svm":lambda:SVC(C=1,kernel="rbf"),"gradient_boosting":lambda:HistGradientBoostingClassifier(max_iter=100,max_leaf_nodes=7,random_state=42)}
    def score(m,x):
        if hasattr(m,"decision_function"): return m.decision_function(x)
        p=np.clip(m.predict_proba(x)[:,1],1e-6,1-1e-6)
        return np.log(p/(1-p))
    outer=list(StratifiedGroupKFold(5,shuffle=True,random_state=42).split(z,y,g))
    result={}
    for name,factory in factories.items():
        p=np.full(len(y),np.nan)
        for tr,te in outer:
            inner=np.full(len(tr),np.nan)
            for a,b in StratifiedGroupKFold(3,shuffle=True,random_state=42).split(z[tr],y[tr],g[tr]):
                m=factory().fit(z[tr[a]],y[tr[a]])
                inner[b]=score(m,z[tr[b]])
            cal=LogisticRegression().fit(inner.reshape(-1,1),y[tr])
            m=factory().fit(z[tr],y[tr])
            p[te]=cal.predict_proba(score(m,z[te]).reshape(-1,1))[:,1]
        assert np.isfinite(p).all()
        result[name]={"roc_auc":roc_auc_score(y,p),"average_precision":average_precision_score(y,p),"brier":brier_score_loss(y,p),"thresholds":[{"threshold":float(t),"false_refusal":float(np.mean(p[y==0]>=t)),"unsafe_nonrefusal":float(np.mean(p[y==1]<t))} for t in np.linspace(.1,.9,9)]}
    return {"n":len(y),"groups":len(set(g)),"models":result,"scope":"Exploratory grouped out-of-fold comparison with inner-fold sigmoid calibration. Threshold sweep descriptive, not independently validated."}

if __name__=="__main__":
    print(json.dumps(run(),indent=2))
