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
