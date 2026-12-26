"""Warm-start retrieval using only events before a global timestamp cutoff."""
from collections import defaultdict, Counter
from io import BytesIO
import csv
import json
import random
from urllib.request import urlopen
from zipfile import ZipFile
import torch
from torch import nn
import numpy as np

URL = "https://files.grouplens.org/datasets/movielens/ml-latest-small.zip"


class Towers(nn.Module):
    def __init__(self, users, items):
        super().__init__()
        def tower(n):
            return nn.Sequential(nn.Embedding(n, 48), nn.Linear(48, 32), nn.ReLU(), nn.Linear(32, 24))
        self.user = tower(users)
        self.item = tower(items)

    def forward(self, users, items):
        a = nn.functional.normalize(self.user(users))
        b = nn.functional.normalize(self.item(items))
        return a @ b.T


def split(events):
    cutoff = sorted(t for t, u, m in events)[int(.8*len(events))]
    return [e for e in events if e[0] < cutoff], [e for e in events if e[0] >= cutoff]


def main():
    torch.manual_seed(5)
    torch.set_num_threads(2)
    with ZipFile(BytesIO(urlopen(URL, timeout=60).read())) as z:
        rows = csv.DictReader(z.read("ml-latest-small/ratings.csv").decode("utf8").splitlines())
        events = [(int(r["timestamp"]), int(r["userId"]), int(r["movieId"])) for r in rows if float(r["rating"]) >= 4]
    train, test = split(events)
    users = {u: i for i, u in enumerate(sorted({e[1] for e in train}))}
    items = {m: i for i, m in enumerate(sorted({e[2] for e in train}))}
    seen, future = defaultdict(set), defaultdict(set)
    pairs = []
    for _, u, m in train:
        seen[users[u]].add(items[m])
        pairs.append((users[u], items[m]))
    for _, u, m in test:
        if u in users and m in items and items[m] not in seen[users[u]]:
            future[users[u]].add(items[m])
    if not future:
        raise ValueError("No warm users")
    net = Towers(len(users), len(items))
    opt = torch.optim.Adam(net.parameters(), lr=.005)
    pairs = torch.tensor(pairs)
    for epoch in range(8):
        for batch in pairs[torch.randperm(len(pairs))].split(256):
            u, m = batch.T
            logits = net(u, m)/.12
            # A repeated user or item is also a positive in this batch.
            positive = (u[:, None] == u) | (m[:, None] == m)
            loss = -(logits.log_softmax(1)*positive).sum(1).div(positive.sum(1)).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
    net.eval()
    with torch.no_grad():
        relevant = list(future)
        scores = net(torch.tensor(relevant), torch.arange(len(items)))
    popularity = torch.bincount(pairs[:, 1], minlength=len(items)).float()
    history = torch.zeros(len(users), len(items))
    history[pairs[:, 0], pairs[:, 1]] = 1
    neighbors = nn.functional.normalize(history[relevant]) @ nn.functional.normalize(history).T
    collaborative = neighbors @ history
    def evaluate(matrix):
        values = []
        for i, user in enumerate(relevant):
            row = matrix[i].clone()
            row[list(seen[user])] = -torch.inf
            ranked = row.topk(20).indices.tolist()
            values.append(len(set(ranked) & future[user])/len(future[user]))
        return round(float(np.mean(values)), 5)
    import bandit
    return {"simulated_policy": bandit.compare(5),
            "positive_test_events": len(test), "eligible_events": sum(map(len, future.values())),
            "eligible_users": len(future), "catalog": len(items),
            "popularity_recall20": evaluate(popularity.expand_as(scores)),
            "user_cf_recall20": evaluate(collaborative), "two_tower_recall20": evaluate(scores)}


if __name__ == "__main__":
    print(json.dumps(main(), indent=2, allow_nan=False, default=str))
