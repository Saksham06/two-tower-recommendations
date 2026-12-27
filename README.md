# Candidate retrieval · when is personalization worth using?

A streaming service needs a shortlist before a more expensive ranking step. This experiment compares popularity, cosine user collaborative filtering and separate PyTorch towers against the same eligible catalog. Each tower can be encoded independently, making precomputed item vectors possible.

[GroupLens MovieLens latest-small](https://grouplens.org/datasets/movielens/latest/) supplies public research ratings. Ratings of four or higher count as implicit positives. A global time split keeps simultaneous events together. The catalog is fixed at the cutoff. A returning viewer has at least one training like. Someone with earlier low ratings only is new to this model.

## What happens on a viewer’s first visit?

The service has no personal scores for a new viewer. Each policy therefore recommends the 20 most frequently liked training titles to that viewer. For returning viewers, it removes earlier likes, breaks score ties by movie ID and returns up to 20 titles. The two-tower loss checks all training likes against each batch of distinct candidates. Unobserved preferences can still be false negatives.

The main comparison in **policy_results** averages recall equally across viewers. A future favorite outside the catalog counts as a miss. **catalog_coverage** measures how much of the training catalog appears in any shortlist. The three top-level recall scores restrict the comparison to returning viewers and reachable titles, which helps isolate ranking quality.

## Would I deploy the towers?

I would keep popularity as the default. In [this run](https://github.com/Saksham06/two-tower-recommendations/actions/runs/52047932758), 92 of 118 viewers had no prior likes and 1,754 of 9,716 future likes fell outside the 5,186-title catalog. Only 24 of 26 returning viewers had a reachable target.

| Policy | All viewers, recall@20 | Returning viewers, recall@20 | Distinct titles shown |
| --- | ---: | ---: | ---: |
| Popularity | 9.46% | 6.11% | 80 |
| User collaborative filtering | 9.56% | 6.55% | 89 |
| Two towers | 9.06% | 4.28% | 338 |

The towers reached more titles but recovered fewer future likes. Collaborative filtering gained only 0.10 percentage points overall on one split. Before running a live test I would repeat the comparison at several cutoffs and check whether the returning-viewer gain persists. Ratings reveal neither exposure nor watch time.

## Online extension

[LinUCB simulation](bandit.py) tests whether a context-aware reranker can outperform one fixed placement under simulated rewards. Run **python bandit.py**. MovieLens has no logged action probabilities, so the simulation is isolated from historical recall and cannot establish online lift.

## Reproduce

From this repository, run the same container check as [GitHub Actions](https://github.com/Saksham06/two-tower-recommendations/actions). Docker Compose downloads dependencies on first use.

~~~sh
docker compose up --build --abort-on-container-exit --exit-code-from lab
docker compose down -v
~~~

The lab runs [tests](test_lab.py) before the [experiment](run.py). The final JSON in the log records the result. Removing volumes clears only the disposable Compose project state.
