"""Movie retrieval with a popularity fallback using only events before a global timestamp cutoff."""
from collections import defaultdict
from io import BytesIO
import csv
import json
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


def rank(scores, blocked, k=20):
    # Stable ties follow the sorted movie IDs. Never pad with previously liked items.
    order = scores.argsort(descending=True, stable=True).tolist()
    return [i for i in order if i not in blocked][:k]


def evaluate_policy(matrix, popularity, users, items, seen, targets):
    by_segment = {"returning": [], "new": []}
    exposed = set()
    fallback = rank(popularity, set())
    for uid, movies in targets.items():
        user = users.get(uid)
        if user is None:
            ranked, segment = fallback, "new"
        else:
            ranked, segment = rank(matrix[user], seen[user]), "returning"
        exposed.update(ranked)
        # Raw IDs stay in the denominator even when no embedding exists.
        hits = sum(items.get(movie) in ranked for movie in movies)
        by_segment[segment].append(hits / len(movies))
    def mean(xs):
        return round(sum(xs) / len(xs), 6) if xs else None
    return {"all_recall20": mean(by_segment["new"] + by_segment["returning"]),
            "new_recall20": mean(by_segment["new"]),
            "returning_recall20": mean(by_segment["returning"]),
            "distinct_recommended": len(exposed),
            "catalog_coverage": round(len(exposed) / len(items), 6)}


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
    targets = defaultdict(set)
    for _, u, m in test:
        if u in users and m in items and items[m] in seen[users[u]]:
            continue
        targets[u].add(m)
        if u in users and m in items and items[m] not in seen[users[u]]:
            future[users[u]].add(items[m])
    if not future:
        raise ValueError("No warm users")
    net = Towers(len(users), len(items))
    opt = torch.optim.Adam(net.parameters(), lr=.005)
    pairs = torch.tensor(pairs)
    history = torch.zeros(len(users), len(items))
    history[pairs[:, 0], pairs[:, 1]] = 1
    for epoch in range(8):
        for batch in pairs[torch.randperm(len(pairs))].split(256):
            u, m = batch.T
            candidates = torch.unique(m)
            logits = net(u, candidates)/.12
            # Include all known training likes among the candidate titles.
            positive = history[u[:, None], candidates[None, :]]
            loss = -(logits.log_softmax(1)*positive).sum(1).div(positive.sum(1)).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
    net.eval()
    with torch.no_grad():
        scores = net(torch.arange(len(users)), torch.arange(len(items)))
    popularity = history.sum(0)
    normalized = nn.functional.normalize(history)
    collaborative = (normalized @ normalized.T) @ history
    policies = {"popularity": popularity.expand_as(scores),
                "user_cf": collaborative, "two_tower": scores}
    full = {name: evaluate_policy(mat, popularity, users, items, seen, targets)
            for name, mat in policies.items()}

    def evaluate(matrix):
        values = []
        for user, truth in future.items():
            ranked = rank(matrix[user], seen[user])
            values.append(len(set(ranked) & truth) / len(truth))
        return round(float(np.mean(values)), 5)
    import bandit
    return {"simulated_policy": bandit.compare(5),
            "all_users": len(targets), "new_users": len(set(targets) - set(users)),
            "unique_targets": sum(map(len, targets.values())),
            "unseen_title_targets": sum(m not in items for ms in targets.values() for m in ms),
            "policy_results": full,
            "positive_test_events": len(test), "eligible_events": sum(map(len, future.values())),
            "eligible_users": len(future), "catalog": len(items),
            "popularity_recall20": evaluate(popularity.expand_as(scores)),
            "user_cf_recall20": evaluate(collaborative), "two_tower_recall20": evaluate(scores)}


if __name__ == "__main__":
    print(json.dumps(main(), indent=2, allow_nan=False, default=str))
