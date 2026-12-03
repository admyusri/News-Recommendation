# Section A — Personalised News Recommendation

A fully reproducible notebook (`news_recommender.ipynb`) that runs the chain the brief asks for:
**business problem → data understanding → preparation → insights → modeling → evaluation → business recommendation**.

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
jupyter lab news_recommender.ipynb                        # then: Run → Run All Cells (~2–4 min on a laptop)
```

The three CSVs live in `data/`; override the location with `DATA_DIR=/path/to/csvs`. All randomness is seeded (`SEED = 42`).

| Folder | Contents |
|---|---|
| `data/` | `user_demographics.csv`, `user_article_history.csv`, `article_list.csv` |
| `figures/` | Every chart, saved at 200 dpi (also used in the presentation) |
| `outputs/` | `cleaning_decision_log.csv`, `user_features.csv`, `article_features.csv`, `user_segments.csv`, `recommendations_top10.csv`, `test_metrics.csv`, `results_summary.json` |

## Headline results (test set, 15–21 Aug 2026, 2,010 read events, 148 readers)

| Model | HR@10 | NDCG@10 | MRR | Categories per list |
|---|---|---|---|---|
| Random | 0.032 | 0.017 | 0.022 | 4.6 |
| Most recent (fresh feed, today's experience) | 0.396 | 0.186 | 0.145 | 4.3 |
| Trending (24 h) | 0.122 | 0.061 | 0.060 | 2.9 |
| Gravity (trending × time decay) | 0.378 | 0.193 | 0.159 | 3.8 |
| Content-based | 0.250 | 0.142 | 0.128 | 1.4 |
| Hybrid LTR (LightGBM LambdaRank) | 0.424 | 0.219 | 0.180 | 3.3 |
| **Switching hybrid (final)** | **0.427** | **0.220** | **0.180** | **3.3** |

* **The switching hybrid beats the fresh feed** by +18% NDCG@10 (user-clustered bootstrap 95% CI for the difference: +0.014 to +0.054) and +8% HR@10 (CI −0.001 to +0.067). It also beats the best popularity baseline (Gravity) on both metrics, significantly.
* **Demographics add no lift** (Δ HR@10 = −0.002, CI −0.012 to +0.008), so the production model uses behaviour only.
* **Fairness parity:** HR@10 is about 0.43 for both genders and 0.42–0.50 across ethnic groups. Race is used only for this audit, never as an input.
* **One reserved "interest slot"** keeps HR@10 flat on test while raising the share of the list in the reader's top non-News interest from 19% to 28%.

## Core assumptions and data-preparation decisions

The full log, with row counts, is `outputs/cleaning_decision_log.csv`; every decision is explained inline in Part C.

| Issue found | Treatment | Rationale |
|---|---|---|
| **All 5,426 `is_viewed = 0` rows** belong to 6 users, are stamped exactly 13:30:00 daily (Jul–Dec 2025), and none was ever viewed | Moved to a separate `exposures` table; excluded from behavioural features; analysed separately | A system batch exposure (digest or push), not reader behaviour. Left in, it would make 6 users look like the heaviest readers |
| **Extract capped at ~30 records per user** (267 of 305 users have exactly 30) | Frequency measured as *reading velocity* (views ÷ observed span); trends not interpreted as growth; tenure and churn modeling avoided | Totals are truncated; the Aug 2026 "surge" is a sampling artifact |
| Repeat views ≤ 30 min apart (61% within 5 s) | Collapsed into the first view | Tracker double-fires and refreshes inflate raw page views by ~26% |
| Repeat views > 30 min apart | Kept as `n_return_reads` (interest strength); first view = the event | A return visit is strong interest but not a new discovery; prevents evaluation leakage |
| 8 NULL `article_id` | Dropped (0.06%) | Unattributable |
| 95 views of 62 article IDs missing from `article_list` | Kept for activity metrics; excluded from content features and evaluation | The read happened, but there is no metadata |
| 20 reads time-stamped before the article's publish time | Article age clipped to 0, flagged, excluded from evaluation | The publish field likely stores a later update time; hour patterns rule out a time-zone shift |
| Missing sentiment (552 articles; 100% of Food, 97% of Starpicks) | Explicit `Unknown` level, not imputed | Missing not at random; imputing "Neutral" would invent signal |
| Same title on different IDs (6 pairs) | IDs kept; `story_key` de-duplicates stories within a list | Recurring templated stories and cross-posts are distinct items, but a reader should not see a headline twice |
| Education (32 labels), occupation (132 free-text values, HTML entities), city (60 values, synonyms) | Ordinal education bands (highest level wins); 8 occupation groups; city → state → region | Consistent, analysable groups |
| **Class imbalance** (1 positive among ~50–350 candidates per request) | Handled by the problem framing: a *ranking* objective (LambdaRank), metrics that are insensitive to imbalance (HR, NDCG, MRR), and negative subsampling (60 per request) for training only | Accuracy and AUC would be misleading; full candidate pools are used for validation and test |

Other assumptions: `record_datetime` and `content_publish_datetime` are both Malaysia local time; a first view is positive implicit feedback; the 305 readers are registered users and do not represent all visitors (the panel is 73% Chinese, 67% male, 61% Klang Valley).

## Modeling choices and justification

* **Framing:** next-read ranking. At time *t*, rank every article published in the previous 72 h (minus those already read) so that the article the reader actually opened comes first. 82% of reads happen within 24 h of publication and the median read happens at 3.5 h, so a fresh pool is the realistic candidate set.
* **Why not pure collaborative filtering?** About 97% of test-period reads are of articles that had **no reads before the test period**, and 83% of read articles have a single reader. Matrix factorisation cannot score items it has never seen. Collaborative signal still enters through **real-time popularity**.
* **Why LightGBM LambdaRank?** It directly optimises the list metric, learns non-linear interactions between about 20 tabular features, handles missing values natively (cold users), trains in seconds, and is explainable. A deep two-tower model is not justified at this data volume (see the trade-off table in Part H3).
* **Features (all point-in-time):** article age; real-time popularity over 1, 6, 24 and 72 h; category, sentiment and title length; the reader's recency-weighted category and sentiment affinity (14-day half-life); recent-5 category share; title-embedding similarity (TF-IDF → 100-d LSA) to the reader's history; personalised freshness (candidate age vs the reader's typical read age); and history depth.
* **Cold start:** new readers get the fresh feed until their first read; the threshold τ = 1 was chosen on validation. New articles are scored from content and freshness immediately.

## Validation methodology and leakage controls

* **Forward-in-time split:** train Jul 2025 → 7 Aug 2026; validate 8–14 Aug (early stopping, λ and τ tuning); test 15–21 Aug, touched once. A random split would let the model learn from reads after the prediction moment, including an article's eventual popularity, and would overstate performance.
* **Every feature is computed strictly before the request timestamp.** One function, `build_request()`, serves training, evaluation and production scoring, so there is no train/serve skew.
* TF-IDF vocabulary and LSA are fitted only on titles published before the validation start.
* Reader profiles update online during validation and test (as a production feature store would); model weights stay frozen.
* Significance uses a **user-clustered bootstrap** (2,000 resamples of readers), because events from one reader are correlated.

## Limitations and next steps

See the end of the notebook. In short: the panel is small and skewed; the candidate catalog contains only articles someone read; popularity is measured within the panel only; there are no impression logs (so the evaluation predicts next reads, not CTR); and truncated histories rule out churn modeling.
Next steps: impression, dwell and subscription logs; multilingual sentence embeddings; site-wide real-time popularity; a diversity re-ranker; then the A/B test designed in Part J.
