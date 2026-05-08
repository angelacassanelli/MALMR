# SLMReranker

Multi-agent reranking pipeline that produces two final rankings per user:

- an `accuracy` list that prioritizes recommendation relevance
- a `diversity` list that increases category diversity while keeping relevance high

The system starts from a base top-`n` recommender list such as `ItemKNN_200.tsv` or `UserKNN_200.tsv`, dispatches items to category and heuristic specialists, then merges their outputs into the two final rankings.

## Pipeline

For each user:

1. The base recommender provides the input ranking.
2. The dispatcher builds:
   - one subset per category
   - one full-list input for the `accuracy` heuristic
   - one full-list input for the `diversity` heuristic
3. Six category agents rerank items for user relevance inside their own category.
4. The `accuracy` heuristic agent reranks the full list for list-wise accuracy.
5. The `diversity` heuristic agent reranks the full list for list-wise diversity.
6. The merger combines those partial rankings into:
   - `accuracy_ranked_items`
   - `diversity_ranked_items`

## Current Merger

The current merger is implemented in [scripts/slm_reranker/tools.py](scripts/slm_reranker/tools.py).

### Shared signals

- `rank_score(rank) = 1 / log2(rank + 1)`
- `H_v(i)`: discounted heuristic score for variant `v`
- `C_own(i)`: discounted score of item `i` in its own category agent
- `C_avg(i)`: average discounted score across category agents that ranked `i`
- `C(i) = 0.75 * C_own(i) + 0.25 * C_avg(i)`
  If `C_own(i)` is unavailable, the merger falls back to `C_avg(i)`.

The merger accepts category partial-list keys in either form:

- dispatcher keys such as `electronics`
- canonical wrapper keys such as `electronics_agent_wrapper`

### Accuracy branch

The accuracy list is static and relevance-first:

`S_acc(i) = 0.70 * H_acc(i) + 0.20 * C(i) + 0.10 * sqrt(H_acc(i) * C(i))`

This branch does not use the diversity heuristic.

### Diversity branch

The diversity list is built greedily, one position at a time.

Relevance backbone:

`Rel_div(i) = 0.65 * H_div(i) + 0.35 * C(i)`

Diversity gain:

`Gain_div(i | S) = 0.70 * avg_hierarchical_distance(i, S) + 0.30 * hierarchical_prefix_novelty(i, S)`

The candidate pool is relevance-constrained:

- positions `1-25`: top `15` remaining items by `Rel_div`
- positions `26-50`: top `20`
- positions `51+`: top `30`

The final step score is:

`S_div(i | S, t) = (1 - lambda_t) * Rel_div(i) + lambda_t * Gain_div(i | S)`

with:

- `lambda_t = 0.22` for positions `1-25`
- `lambda_t = 0.16` for positions `26-50`
- `lambda_t = 0.10` afterwards

First-pick behavior:

- when `S` is empty, pairwise distance is undefined
- the merger therefore uses global rarity of the candidate-set category prefixes as the initial novelty signal

## Main Inputs

- [resources/config.yaml](resources/config.yaml)
- [resources/prompts_v2.yaml](resources/prompts_v2.yaml)
- [data/recommendations/ItemKNN_200.tsv](data/recommendations/ItemKNN_200.tsv)
- [data/recommendations/UserKNN_200.tsv](data/recommendations/UserKNN_200.tsv)
- [data/processed/test_users_50.tsv](data/processed/test_users_50.tsv)
- [data/processed/item_category_mapping.json](data/processed/item_category_mapping.json)
- [data/processed/item_metadata.jsonl](data/processed/item_metadata.jsonl)
- [data/processed/user_profiles_enriched.jsonl](data/processed/user_profiles_enriched.jsonl)

## Running

Activate the environment and run the orchestrator:

```bash
source .venv/bin/activate
python scripts/slm_reranker/slm_reranker.py \
  --recommendation-method itemknn \
  --users-file test_users_50.tsv \
  --prompts-file prompts_v2.yaml
```

`prompts_v2.yaml` is the current default bundled prompt file, so `--prompts-file`
can be omitted unless you want to point to a different prompt configuration.

Valid methods:

- `itemknn`
- `userknn`

The `users-file` argument is resolved relative to `data/processed/`.

## Outputs

The reranker writes:

- `data/reranked/MALMR_<...>_accuracy_<timestamp>.tsv`
- `data/reranked/MALMR_<...>_diversity_<timestamp>.tsv`
- `data/errors/MALMR_<...>_error_counts_<timestamp>.tsv`
- `log/MALMR_<...>_<timestamp>.log`

## Metrics

Diversity and agreement metrics live in [scripts/metrics](scripts/metrics):

- `intra_list_diversity.py`
- `position_aware_intra_list_diversity.py`
- `hierarchical_shannon_entropy.py`
- `normalized_hierarchical_shannon_entropy.py`
- `position_aware_hierarchical_shannon_entropy.py`
- `hierarchical_gini_simpson.py`
- `position_aware_hierarchical_gini_simpson.py`
- `kendall_tau.py`
- `kendall_w.py`
- `relevance_metrics.py`

`relevance_metrics.py` evaluates:

- `accuracy`
- `precision`
- `recall`
- `hit_ratio`
- `ndcg`

against [data/recommendations/user_item_ratings_test.tsv](data/recommendations/user_item_ratings_test.tsv).
