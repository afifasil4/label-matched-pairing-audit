"""
AUROC with an approximate interval, operating-point metrics, expected calibration error (ECE) and the rank correlation
of vacuity with the absolute error.

auroc_with_ci uses a standard-error formula of the Hanley and McNeil type and a normal approximation, clipped to [0, 1].
The intervals in the paper do not come from this function. They come from a bootstrap over patients, or over Cases
(patient identifiers) for the BUS-BRA ultrasound model.
operating_point_metrics uses the Youden threshold of the scores it receives, unless a threshold is given.
expected_calibration_error bins the confidence max(p, 1 - p) in equal bins on [0.5, 1].
"""
import numpy as np
from sklearn.metrics import roc_auc_score, accuracy_score, f1_score, precision_score, confusion_matrix, roc_curve
from scipy.stats import norm, spearmanr


def auroc_with_ci(y_true, y_score, alpha=0.05):
    auc = roc_auc_score(y_true, y_score)
    n1, n0 = (np.asarray(y_true)==1).sum(), (np.asarray(y_true)==0).sum()
    q1, q2 = auc/(2-auc), 2*auc**2/(1+auc)
    se = np.sqrt((auc*(1-auc)+(n1-1)*(q1-auc**2)+(n0-1)*(q2-auc**2))/(n1*n0))
    z = norm.ppf(1-alpha/2)
    return auc, max(0,auc-z*se), min(1,auc+z*se)

def youden_threshold(y_true, y_score):
    fpr, tpr, th = roc_curve(y_true, y_score)
    return th[np.argmax(tpr-fpr)]

def operating_point_metrics(y_true, y_score, threshold=None):
    y_true, y_score = np.asarray(y_true), np.asarray(y_score)
    if threshold is None:
        threshold = youden_threshold(y_true, y_score)
    y_pred = (y_score >= threshold).astype(int)
    tn,fp,fn,tp = confusion_matrix(y_true, y_pred, labels=[0,1]).ravel()
    return {"threshold": threshold, "accuracy": accuracy_score(y_true,y_pred),
            "sensitivity": tp/(tp+fn) if tp+fn>0 else 0,
            "specificity": tn/(tn+fp) if tn+fp>0 else 0,
            "precision": precision_score(y_true,y_pred,zero_division=0),
            "f1": f1_score(y_true,y_pred,zero_division=0)}

def expected_calibration_error(y_true, y_score, n_bins=15):
    confidence = np.maximum(y_score, 1-y_score)
    correct = ((y_score>=0.5).astype(int)==y_true).astype(float)
    edges = np.linspace(0.5,1.0,n_bins+1)
    ece = sum(m.sum()/len(y_true)*abs(correct[m].mean()-confidence[m].mean())
              for i in range(n_bins) if (m:=(confidence>edges[i])&(confidence<=edges[i+1])).any())
    return ece

def evaluate_all(y_true, y_score, vacuity=None):
    auc, lo, hi = auroc_with_ci(y_true, y_score)
    ops = operating_point_metrics(y_true, y_score)
    ece = expected_calibration_error(y_true, y_score)
    r = {"auroc":auc,"auroc_ci_lo":lo,"auroc_ci_hi":hi,"ece":ece,**ops}
    if vacuity is not None:
        rho, p = spearmanr(vacuity, np.abs(y_score-y_true))
        r["unc_err_spearman"], r["unc_err_pval"] = rho, p
    return r
