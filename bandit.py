"""Seeded contextual bandit sandbox, independent of MovieLens."""
import numpy as np


def compare(seed=5, rounds=3000):
    rng = np.random.default_rng(seed)
    a = np.stack([np.eye(3), np.eye(3)])
    b = np.zeros((2, 3))
    regret, fixed = 0., 0.
    for _ in range(rounds):
        segment = rng.integers(2)
        x = np.array([1, segment, 1-segment])
        p = np.array([.7, .3]) if segment else np.array([.2, .65])
        inv = np.linalg.inv(a)
        scores = [x@inv[i]@b[i] + .8*np.sqrt(x@inv[i]@x) for i in range(2)]
        arm = np.argmax(scores)
        reward = rng.random() < p[arm]
        a[arm] += np.outer(x, x)
        b[arm] += x*reward
        regret += p.max()-p[arm]
        fixed += p.max()-p[1]
    return {"linucb_regret": float(regret), "fixed_regret": float(fixed)}


if __name__ == "__main__":
    print(compare())
