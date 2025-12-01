import pandas as pd

def demo_bpr_recommendations(model, user_to_idx, idx_to_movie, movies, ratings, train_data, top_k=10):
    demo_users_idx = [0, 100, 500]  # 3 user mẫu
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
    final_df.to_csv("data_recommendations_demo.csv", index=False, encoding='utf-8-sig')