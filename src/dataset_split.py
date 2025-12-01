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
    return train, test