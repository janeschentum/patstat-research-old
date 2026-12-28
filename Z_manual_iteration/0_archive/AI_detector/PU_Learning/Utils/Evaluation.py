import torch
import numpy as np
from sklearn.metrics import roc_auc_score

def cal_metri(labels,predicts1,thold):
    length = len(labels)
    assert length == len(predicts1), "labels和predicts的长度需要一致！"
    assert length != 0, "length不应当为0！"
    predicts = [1 if i > thold else 0 for i in predicts1]
    TP = 0
    FP = 0
    TN = 0
    FN = 0
    for i in range(len(predicts)):
        if predicts[i] == 1 and labels[i] == 1:
            TP+=1
        elif predicts[i] == 1 and labels[i] == 0:
            FP+=1
        elif predicts[i] == 0 and labels[i] == 0:
            TN+=1
        elif predicts[i] == 0 and labels[i] == 1:
            FN+=1
    num_pos_pred = TP + FP
    accuracy = (TP + TN) / length
    precision = TP / (TP + FP) if (TP + FP) else np.nan
    recall = TP / (TP + FN) if (TP + FN) else np.nan
    F1_SCORE = 2*precision*recall/(precision+recall) if (precision+recall) else np.nan
    AUC = roc_auc_score(labels, predicts1) if 1 in labels and 0 in labels else np.nan
    return dict(
        PosPredRatio=num_pos_pred/length,
        TP_Ratio=TP/length,
        TN_Ratio=TN/length,
        FP_Ratio=FP/length,
        FN_Ratio=FN/length,
        Accuracy=accuracy,
        AUC=AUC,
        Precision=precision,
        Recall=recall,
        F1=F1_SCORE
    )