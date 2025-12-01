import numpy as np
from sklearn.metrics import mean_squared_error, mean_absolute_error

def rmse(y_true, y_pred):
    return np.sqrt(mean_squared_error(y_true, y_pred))

def mae(y_true, y_pred):
    return mean_absolute_error(y_true, y_pred)

def precision_at_k(recommended, true_items, k=10):
    recommended_k = recommended[:k]
    hits = len(set(recommended_k) & set(true_items))
    return hits / k

def recall_at_k(recommended, true_items, k=10):
    recommended_k = recommended[:k]
    hits = len(set(recommended_k) & set(true_items))
    return hits / len(true_items) if true_items else 0.0

def ndcg_at_k(recommended, true_items, k=10):
    dcg = 0.0
    idcg = 0.0
    for i, item in enumerate(recommended[:k]):
        if item in true_items:
            dcg += 1 / np.log2(i + 2)
    for i in range(min(k, len(true_items))):
        idcg += 1 / np.log2(i + 2)
    return dcg / idcg if idcg > 0 else 0.0

def hit_rate_at_k(recommended, true_items, k=10):
    return int(len(set(recommended[:k]) & set(true_items)) > 0)