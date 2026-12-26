# Candidate retrieval · what should returning viewers see?

A streaming service needs a shortlist before a more expensive ranking step. This experiment compares popularity, cosine user collaborative filtering and separate PyTorch towers against the same eligible catalog. Each tower can be encoded independently, making precomputed item vectors possible.

[GroupLens MovieLens latest-small](https://grouplens.org/datasets/movielens/latest/) supplies public research ratings. Ratings of four or higher count as implicit positives. A global time split keeps simultaneous events together. Evaluation removes previously liked items and reports macro recall@20 for users and titles seen in training. The reported warm-user count matters because different viewers were active in different years. Unrated items are not confirmed dislikes.

## Online extension

[LinUCB simulation](bandit.py) tests whether a context-aware reranker can outperform one fixed placement under simulated rewards. Run **python bandit.py**. MovieLens has no logged action probabilities, so the simulation is isolated from historical recall and cannot establish online lift. The training loss uses in-batch negatives. Other liked items can appear as false negatives.

## Reproduce

From this repository, run the same container check as [GitHub Actions](https://github.com/Saksham06/two-tower-recommendations/actions). Docker Compose downloads dependencies on first use.

~~~sh
docker compose up --build --abort-on-container-exit --exit-code-from lab
docker compose down -v
~~~

The lab runs [tests](test_lab.py) before the [experiment](run.py). The final JSON in the log records the result. Removing volumes clears only the disposable Compose project state.
