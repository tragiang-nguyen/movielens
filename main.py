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
from src.evaluate import evaluate_bpr_model  # ← mới tạo riêng cho BPR
from demo_recommendations import demo_bpr_recommendations  # ← chỉ demo BPR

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
