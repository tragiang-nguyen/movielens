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

                loss = -F.logsigmoid(pos_scores.unsqueeze(1) - neg_scores).sum(dim=1).mean()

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
            return self(u.to(device), i.to(device)).item()