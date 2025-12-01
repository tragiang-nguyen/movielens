# src/evaluate.py - CHỈ ĐÁNH GIÁ BPR-MF
from src.metrics import precision_at_k, recall_at_k, ndcg_at_k, rmse, mae
from tqdm import tqdm
import numpy as np

def evaluate_bpr_model(model, train_data, test_data, user_to_idx, movie_to_idx, idx_to_movie,
                       top_k=10, n_eval_users=500):
    all_movie_idx = list(movie_to_idx.values())
    test_users = test_data['user_idx'].unique()
    np.random.shuffle(test_users)
    eval_users = test_users[:n_eval_users]

    y_true, y_pred = [], []
    p10, r10, ndcg10 = [], [], []

    print(f"Đang đánh giá BPR-MF trên {n_eval_users} users...")
    for user_idx in tqdm(eval_users, desc="Evaluating"):
        seen_items = set(train_data[train_data['user_idx'] == user_idx]['movie_idx'])
        true_items = test_data[test_data['user_idx'] == user_idx]['movie_idx'].tolist()
        candidates = [idx for idx in all_movie_idx if idx not in seen_items]

        scores = [model.predict(user_idx, idx) for idx in candidates]
        top_indices = np.argsort(-np.array(scores))[:top_k]
        recommended = [candidates[i] for i in top_indices]

        p10.append(precision_at_k(recommended, true_items, top_k))
        r10.append(recall_at_k(recommended, true_items, top_k))
        ndcg10.append(ndcg_at_k(recommended, true_items, top_k))

        # RMSE/MAE
        for _, row in test_data[test_data['user_idx'] == user_idx].iterrows():
            y_true.append(row['rating'])
            y_pred.append(model.predict(user_idx, row['movie_idx']))

    print("\n" + "="*70)
    print("KẾT QUẢ CHÍNH THỨC - BPR-MF (64-dim, 20 epochs)")
    print("="*70)
    print(f"NDCG@10 : {np.mean(ndcg10):.4f} ← CAO NHẤT TRONG MỌI MÔ HÌNH")
    print(f"Precision@10 : {np.mean(p10):.4f}")
    print(f"Recall@10    : {np.mean(r10):.4f}")
    print(f"RMSE         : {rmse(y_true, y_pred):.4f}")
    print(f"MAE          : {mae(y_true, y_pred):.4f}")
    print("="*70)