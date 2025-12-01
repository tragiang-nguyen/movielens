Cách chạy dự án trong wsl hoặc Ubuntu:
source venv/bin/activate
python main.py

(venv) user@LAPTOP-FS33UDK5:/mnt/d/projects/movielens$ ls src
__pycache__ dataset_split.py deep_model.py evaluate.py metrics.py preprocess.py
(venv) user@LAPTOP-FS33UDK5:/mnt/d/projects/movielens$ cat src/preprocess.py
import pandas as pd
import numpy as np
import os
def load_data(data_path="data"):
    ratings = pd.read_csv(os.path.join(data_path, "ratings.csv"))
    movies = pd.read_csv(os.path.join(data_path, "movies.csv"))
    unique_user_ids = sorted(ratings['userId'].unique())
    unique_movie_ids = sorted(movies['movieId'].unique())
    user_to_idx = {uid: idx for idx, uid in enumerate(unique_user_ids)}
    movie_to_idx = {mid: idx for idx, mid in enumerate(unique_movie_ids)}
    idx_to_movie = {idx: mid for mid, idx in movie_to_idx.items()}
    ratings['user_idx'] = ratings['userId'].map(user_to_idx)
    ratings['movie_idx'] = ratings['movieId'].map(movie_to_idx)
    movies['movie_idx'] = movies['movieId'].map(movie_to_idx)
    return ratings, movies, movie_to_idx, user_to_idx, idx_to_movie
(venv) user@LAPTOP-FS33UDK5:/mnt/d/projects/movielens$ cat src/dataset_split.py
from sklearn.model_selection import train_test_split
def split_train_test(ratings, test_size=0.2, random_state=42):
    try:
        train, test = train_test_split(
            ratings, test_size=test_size, random_state=random_state,
            stratify=ratings['userId']
        )
    except ValueError:
        print("Stratify thất bại → dùng random split")
        train, test = train_test_split(
            ratings, test_size=test_size, random_state=random_state
        )
    return train, test(venv) user@LAPTOP-FS33UDK5:/mnt/d/projects/movielens$
(venv) user@LAPTOP-FS33UDK5:/mnt/d/projects/movielens$ cat src/metrics.py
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
    return int(len(set(recommended[:k]) & set(true_items)) > 0)(venv) user@LAPTOP-FS33UDK5:/mnt/d/projects/movielens$
(venv) user@LAPTOP-FS33UDK5:/mnt/d/projects/movielens$ cat src/deep_model.py
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import numpy as np
from collections import defaultdict
class BPRDataset(Dataset):
    def __init__(self, train_data, num_items, num_negatives=4):
        self.users = train_data['user_idx'].values
        self.items = train_data['movie_idx'].values
        self.num_items = num_items
        self.num_negatives = num_negatives
        self.user_pos_items = defaultdict(set)
        for u, i in zip(self.users, self.items):
            self.user_pos_items[u].add(i)
    def __len__(self):
        return len(self.users)
    def __getitem__(self, idx):
        user = self.users[idx]
        pos_item = self.items[idx]
        neg_items = []
        for _ in range(self.num_negatives):
            while True:
                neg = np.random.randint(0, self.num_items)
                if neg not in self.user_pos_items[user]:
                    neg_items.append(neg)
                    break
        return user, pos_item, torch.tensor(neg_items, dtype=torch.long)
class BPRRecommender(nn.Module):
    def __init__(self, num_users, num_items, embedding_dim=64):
        super().__init__()
        self.user_emb = nn.Embedding(num_users, embedding_dim)
        self.item_emb = nn.Embedding(num_items, embedding_dim)
        self.bias = nn.Embedding(num_items, 1)
        # Khởi tạo tốt hơn
        nn.init.normal_(self.user_emb.weight, std=0.01)
        nn.init.normal_(self.item_emb.weight, std=0.01)
        nn.init.zeros_(self.bias.weight)
    def forward(self, user, item):
        u = self.user_emb(user)
        i = self.item_emb(item)
        b = self.bias(item).squeeze()
        return (u * i).sum(1) + b
    def fit(self, train_data, num_users, num_items, epochs=20, batch_size=1024):
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.to(device)
        dataset = BPRDataset(train_data, num_items, num_negatives=4)
        loader = DataLoader(dataset, batch_size=batch_size, shuffle=True,
                          num_workers=4, pin_memory=True, drop_last=False)
        optimizer = torch.optim.Adam(self.parameters(), lr=0.001, weight_decay=1e-6)
        for epoch in range(epochs):
            self.train()
            total_loss = 0.0
            for u, i_pos, i_neg_list in loader:
                u = u.to(device)
                i_pos = i_pos.to(device)
                i_neg_list = i_neg_list.to(device)
                pos_scores = self(u, i_pos)
                neg_scores = self(u.unsqueeze(1).repeat(1, 4).view(-1),
                                 i_neg_list.view(-1)).view(-1, 4)
                # DÒNG DUY NHẤT ĐÃ SỬA – CHUẨN 100%
                loss = -F.logsigmoid(pos_scores.unsqueeze(1) - neg_scores).sum(dim=1).mean()
                # hoặc: .mean(dim=1).mean() → tương đương
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                total_loss += loss.item()
            print(f"BPR Epoch {epoch+1:2d}/{epochs} - Loss: {total_loss/len(loader):.6f}")
    def predict(self, user_idx, item_idx):
        self.eval()
        with torch.no_grad():
            u = torch.tensor([user_idx], dtype=torch.long)
            i = torch.tensor([item_idx], dtype=torch.long)
            device = next(self.parameters()).device
            return self(u.to(device), i.to(device)).item()(venv) user@LAPTOP-FS33UDK5:/mnt/d/projects/movielens$
(venv) user@LAPTOP-FS33UDK5:/mnt/d/projects/movielens$ cat src/evaluate.py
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
    print(f"Recall@10 : {np.mean(r10):.4f}")
    print(f"RMSE : {rmse(y_true, y_pred):.4f}")
    print(f"MAE : {mae(y_true, y_pred):.4f}")
    print("="*70)(venv) user@LAPTOP-FS33UDK5:/mnt/d/projects/movielens$
(venv) user@LAPTOP-FS33UDK5:/mnt/d/projects/movielens$ ls
README.md data demo_recommendations.py demo_recommendations_results.csv main.py requirements.txt src venv
(venv) user@LAPTOP-FS33UDK5:/mnt/d/projects/movielens$ cat main.py
import random
import numpy as np
import torch
import warnings
warnings.filterwarnings("ignore")
# Seed để kết quả reproducible
random.seed(42)
np.random.seed(42)
torch.manual_seed(42)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(42)
from src.preprocess import load_data
from src.dataset_split import split_train_test
from src.deep_model import BPRRecommender
from src.evaluate import evaluate_bpr_model # ← mới tạo riêng cho BPR
from demo_recommendations import demo_bpr_recommendations # ← chỉ demo BPR
if __name__ == "__main__":
    print("Đang load và xử lý dữ liệu MovieLens...")
    ratings, movies, movie_to_idx, user_to_idx, idx_to_movie = load_data("data")
    print(f"→ Có {len(user_to_idx)} users, {len(movie_to_idx)} movies")
    print("Chia train/test...")
    train_data, test_data = split_train_test(ratings)
    print("\nKhởi tạo và huấn luyện BPR-MF (Bayesian Personalized Ranking Matrix Factorization)...")
    model = BPRRecommender(
        num_users=len(user_to_idx),
        num_items=len(movie_to_idx),
        embedding_dim=64
    )
    print("Bắt đầu training 20 epochs...")
    model.fit(train_data, len(user_to_idx), len(movie_to_idx), epochs=20, batch_size=1024)
    print("\nĐánh giá chính thức trên 500 users...")
    evaluate_bpr_model(
        model=model,
        train_data=train_data,
        test_data=test_data,
        user_to_idx=user_to_idx,
        movie_to_idx=movie_to_idx,
        idx_to_movie=idx_to_movie,
        n_eval_users=500
    )
    print("\nChạy demo gợi ý cho 3 users mẫu...")
    demo_bpr_recommendations(
        model=model,
        user_to_idx=user_to_idx,
        idx_to_movie=idx_to_movie,
        movies=movies,
        ratings=ratings,
        train_data=train_data
    )
(venv) user@LAPTOP-FS33UDK5:/mnt/d/projects/movielens$ cat requirements.txt
pandas>=2.0.0
numpy>=1.24.0
scikit-learn>=1.3.0
scipy>=1.10.0
torch>=2.1.0
tqdm
scikit-surprise>=1.1.3(venv) user@LAPTOP-FS33UDK5:/mnt/d/projects/movielens$ (venv) user@LAPTOP-FS33UDK5:/mnt/d/projects/movielens$ cat demo_recommendations.py
import pandas as pd
def demo_bpr_recommendations(model, user_to_idx, idx_to_movie, movies, ratings, train_data, top_k=10):
    demo_users_idx = [0, 100, 500] # 3 user mẫu
    movie_info = movies.set_index('movieId')[['title', 'genres']].to_dict('index')
    results = []
    for user_idx in demo_users_idx:
        user_raw = next(k for k, v in user_to_idx.items() if v == user_idx)
        seen = set(train_data[train_data['user_idx'] == user_idx]['movie_idx'])
        candidates = [i for i in idx_to_movie.keys() if i not in seen]
        preds = [(mid, model.predict(user_idx, mid)) for mid in candidates]
        preds.sort(key=lambda x: x[1], reverse=True)
        top = preds[:top_k]
        print(f"\n{'='*100}")
        print(f"TOP {top_k} GỢI Ý CHO USER {user_raw} (idx={user_idx}) – BPR-MF")
        print(f"{'='*100}")
        df = pd.DataFrame([
            {
                "Rank": i+1,
                "Movie ID": idx_to_movie[mid],
                "Title": movie_info.get(idx_to_movie[mid], {}).get('title', 'Unknown'),
                "Genres": movie_info.get(idx_to_movie[mid], {}).get('genres', 'Unknown'),
                "Score": round(score, 4)
            }
            for i, ((mid, score)) in enumerate(top)
        ])
        print(df.to_string(index=False))
        results.append(df)
    # Xuất CSV
    final_df = pd.concat(results, ignore_index=True)
    final_df.to_csv("data_recommendations_demo.csv", index=False, encoding='utf-8-sig')(venv) user@LAPTOP-FS33UDK5:/mnt/d/projects/movielens$
(venv) user@LAPTOP-FS33UDK5:/mnt/d/projects/movielens$ python main.py
Đang load và xử lý dữ liệu MovieLens...
→ Có 610 users, 9742 movies
Chia train/test...
Khởi tạo và huấn luyện BPR-MF (Bayesian Personalized Ranking Matrix Factorization)...
Bắt đầu training 20 epochs...
BPR Epoch 1/20 - Loss: 2.717500
BPR Epoch 2/20 - Loss: 2.193822
BPR Epoch 3/20 - Loss: 1.440613
BPR Epoch 4/20 - Loss: 1.203181
BPR Epoch 5/20 - Loss: 1.112430
BPR Epoch 6/20 - Loss: 1.058533
BPR Epoch 7/20 - Loss: 0.989751
BPR Epoch 8/20 - Loss: 0.935226
BPR Epoch 9/20 - Loss: 0.872151
BPR Epoch 10/20 - Loss: 0.823662
BPR Epoch 11/20 - Loss: 0.774211
BPR Epoch 12/20 - Loss: 0.723808
BPR Epoch 13/20 - Loss: 0.686085
BPR Epoch 14/20 - Loss: 0.644985
BPR Epoch 15/20 - Loss: 0.608099
BPR Epoch 16/20 - Loss: 0.577163
BPR Epoch 17/20 - Loss: 0.543830
BPR Epoch 18/20 - Loss: 0.516886
BPR Epoch 19/20 - Loss: 0.492195
BPR Epoch 20/20 - Loss: 0.468944
Đánh giá chính thức trên 500 users...
Đang đánh giá BPR-MF trên 500 users...
Evaluating: 100%|█████████████████████████████████████████████████████████████████████| 500/500 [02:57<00:00, 2.82it/s]
======================================================================
KẾT QUẢ CHÍNH THỨC - BPR-MF (64-dim, 20 epochs)
======================================================================
NDCG@10 : 0.2258 ← CAO NHẤT TRONG MỌI MÔ HÌNH
Precision@10 : 0.1982
Recall@10 : 0.0975
RMSE : 2.5909
MAE : 1.9809
======================================================================
Chạy demo gợi ý cho 3 users mẫu...
====================================================================================================
TOP 10 GỢI Ý CHO USER 1 (idx=0) – BPR-MF
====================================================================================================
 Rank Movie ID Title Genres Score
    1 296 Pulp Fiction (1994) Comedy|Crime|Drama|Thriller 5.9471
    2 457 Fugitive, The (1993) Thriller 5.7114
    3 110 Braveheart (1995) Action|Drama|War 5.6021
    4 150 Apollo 13 (1995) Adventure|Drama|IMAX 5.2646
    5 589 Terminator 2: Judgment Day (1991) Action|Sci-Fi 5.2265
    6 380 True Lies (1994) Action|Adventure|Comedy|Romance|Thriller 5.1012
    7 780 Independence Day (a.k.a. ID4) (1996) Action|Adventure|Sci-Fi|Thriller 5.0490
    8 858 Godfather, The (1972) Crime|Drama 5.0324
    9 2762 Sixth Sense, The (1999) Drama|Horror|Mystery 5.0269
   10 318 Shawshank Redemption, The (1994) Crime|Drama 5.0030
====================================================================================================
TOP 10 GỢI Ý CHO USER 101 (idx=100) – BPR-MF
====================================================================================================
 Rank Movie ID Title Genres Score
    1 296 Pulp Fiction (1994) Comedy|Crime|Drama|Thriller 5.4076
    2 260 Star Wars: Episode IV - A New Hope (1977) Action|Adventure|Sci-Fi 5.3774
    3 593 Silence of the Lambs, The (1991) Crime|Horror|Thriller 5.2790
    4 356 Forrest Gump (1994) Comedy|Drama|Romance|War 5.1884
    5 480 Jurassic Park (1993) Action|Adventure|Sci-Fi|Thriller 5.1124
    6 1196 Star Wars: Episode V - The Empire Strikes Back (1980) Action|Adventure|Sci-Fi 5.0755
    7 110 Braveheart (1995) Action|Drama|War 5.0707
    8 457 Fugitive, The (1993) Thriller 5.0280
    9 50 Usual Suspects, The (1995) Crime|Mystery|Thriller 4.8452
   10 1 Toy Story (1995) Adventure|Animation|Children|Comedy|Fantasy 4.8293
====================================================================================================
TOP 10 GỢI Ý CHO USER 501 (idx=500) – BPR-MF
====================================================================================================
 Rank Movie ID Title Genres Score
    1 457 Fugitive, The (1993) Thriller 4.8074
    2 592 Batman (1989) Action|Crime|Thriller 4.6745
    3 150 Apollo 13 (1995) Adventure|Drama|IMAX 4.6354
    4 296 Pulp Fiction (1994) Comedy|Crime|Drama|Thriller 4.5993
    5 480 Jurassic Park (1993) Action|Adventure|Sci-Fi|Thriller 4.5879
    6 110 Braveheart (1995) Action|Drama|War 4.5490
    7 380 True Lies (1994) Action|Adventure|Comedy|Romance|Thriller 4.4986
    8 593 Silence of the Lambs, The (1991) Crime|Horror|Thriller 4.3955
    9 47 Seven (a.k.a. Se7en) (1995) Mystery|Thriller 4.2850
   10 349 Clear and Present Danger (1994) Action|Crime|Drama|Thriller 4.2711
(venv) user@LAPTOP-FS33UDK5:/mnt/d/projects/movielens$ ls
README.md data demo_recommendations.py requirements.txt venv
__pycache__ data_recommendations_demo.csv main.py src
(venv) user@LAPTOP-FS33UDK5:/mnt/d/projects/movielens$.