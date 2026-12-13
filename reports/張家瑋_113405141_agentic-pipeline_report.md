# DM2026 Lab 1 — Agentic Pipeline Report (20-Newsgroups)

**Student:** 張家瑋 (Chang Chia Wei)  
**Student ID:** 113405141  
**Track:** `agentic-pipeline`  
**Session Log:** `session_logs/agent_pipeline_session.jsonl.enc`

---

## 1. Dataset & Quality Audit

Using `load_dataset_tool` (`load_dataset_1`), we loaded the four Master-notebook categories from `20newsgroups`, yielding **2,257 documents**:

| Category | Documents | Share |
| --- | ---: | ---: |
| `soc.religion.christian` | 599 | 26.54% |
| `sci.med` | 594 | 26.32% |
| `comp.graphics` | 584 | 25.88% |
| `alt.atheism` | 480 | 21.27% |
| **Total** | **2,257** | **100.00%** |

- **Missing values (`missing_2`):** `check_missing_tool` confirmed **0** missing or empty texts.
- **Duplicates (`duplicates_3`):** `check_duplicates_tool` confirmed **0** duplicate documents.
- **Document length distribution (`describe_4`):** Character lengths are strongly right-skewed—mean **1,992.96** characters, standard deviation **3,547.66**, median **1,235**, interquartile range **795–2,059**, minimum **125**, and maximum **60,713** characters.

![20-Newsgroups character length box plot by category](../plots/張家瑋_agentic-pipeline_plot_describe_4.png)

---

## 2. Tokenization, Document-Term Matrix & Sparsity

- **Tokenization (`tokenize_5`):** `tokenize_tool` tokenized all 2,257 documents into lowercase unigrams using NLTK.
- **Document-Term Matrix (`dtm_6`):** `build_dtm_tool` constructed a `(2,257 × 35,788)` count matrix with **365,886** non-zero entries out of **80,773,516** total elements (**99.5470% sparsity**), matching our Master notebook baseline without stopword removal.
- **Term frequencies (`tf_7`):** Without stopword filtering, raw frequencies are dominated by English function words: `the` (29,825), `of` (17,660), `to` (17,222), `and` (13,017), `is` (12,343), `in` (11,226), and `that` (10,723), alongside Usenet header tokens like `edu` (4,675).

![Top 20 most frequent terms in 20-newsgroups](../plots/張家瑋_agentic-pipeline_plot_turn44.png)

The 20×20 raw DTM slice (`heatmap_8`) visually confirms extreme sparsity: almost all cells are zero even across the first 20 documents and 20 alphabetically ordered terms.

![20x20 raw DTM heatmap slice](../plots/張家瑋_agentic-pipeline_plot_heatmap_8.png)

---

## 3. Feature Filtering & Correlation Analysis

### Variance Filtering (`variance_filter_9`)
At `threshold=0.01`, **30,434** of the 35,788 terms (85.04%) were flagged as near-constant, leaving 5,354 higher-variance terms. Because raw counts were used without stopword removal, the highest-variance terms are still high-frequency function words (`the`: 690.27, `of`: 251.62, `to`: 186.71, `and`: 167.98, `is`: 115.43), which vary primarily with document length.

![Top 20 highest-variance terms](../plots/張家瑋_agentic-pipeline_plot_turn56.png)

### Linear (Pearson) vs. Monotonic (Spearman) Correlation for `comp.graphics`
During the first pipeline pass, `pearson_filter_tool` and `spearman_filter_tool` raised `AttributeError: 'bool' object has no attribute 'astype'` because `load_dataset_tool` populates `session.dataframe["category_name"]` rather than `session.labels`. We fixed `tools_filtering.py` through `AgentDev`, re-verified with `pytest`, and re-ran cleanly:

- **Pearson (`pearson_filter_10`):** Top correlated terms for `comp.graphics` mix posting-style cues with a few hardware terms: `thanks` (+0.2778), `re` (-0.2566), `writes` (-0.2337), `keywords` (+0.2330), `who` (-0.2141), `looking` (+0.2135), `vga` (+0.2111), `video` (+0.2095), `people` (-0.2089), and `that` (-0.2077).
- **Spearman (`spearman_filter_11`):** Rank correlation dramatically elevates core domain vocabulary and reduces sensitivity to outlier repeat counts: `graphics` jumps to **+0.5211**, alongside `files` (+0.3167) and strong negative indicators from religion/discussion threads (`that`: -0.3906, `people`: -0.3193, `re`: -0.3122).

![Top 20 Pearson-correlated terms for comp.graphics](../plots/張家瑋_agentic-pipeline_plot_turn64.png)

![Top 20 Spearman-correlated terms for comp.graphics](../plots/張家瑋_agentic-pipeline_plot_turn72.png)

### Feature-to-Feature Correlation Matrix (`corr_matrix_12`)
Across the top 20 highest-variance global terms (`the`, `of`, `to`, `and`, `is`, `in`, `that`, `for`, `it`, `you`, `jpeg`, `not`, `this`, `are`, `be`, `edu`, `as`, `with`, `or`, `on`), function words exhibit strong mutual Pearson correlations (e.g., `the` vs. `of` at **0.944**, `the` vs. `to` at **0.902**) driven by shared document-length scaling, whereas topic-specific `jpeg` correlates much more weakly with generic stopwords (e.g., `the` vs. `jpeg` at **0.284**).

![Top 20 highest-variance feature correlation heatmap](../plots/張家瑋_agentic-pipeline_plot_corr_matrix_12.png)

---

## 4. Per-Category Frequent Pattern Mining

Using `mine_patterns_tool` with per-category local DTMs, English stopwords removed, and TF-IDF filtering:
- **`alt.atheism` — Top-K FAE (`patterns_13`, `k=50`):** Successfully extracted **50** frequent patterns capturing recurring debate vocabulary within atheism threads.
- **`alt.atheism` — MaxFPGrowth (`patterns_14`, `min_sup=15`):** Returned **0** maximal patterns, illustrating how raising `min_sup` on a filtered per-category transaction set can prune all candidate itemsets when no filtered term combination meets the support floor.
- **`comp.graphics` — Top-K FAE (`patterns_15`, `k=50`):** Extracted **50** top-supported technical patterns.

---

## 5. Dimensionality Reduction, Label Binarization & Similarity

- **PCA (`reduction_pca_16`):** 2D PCA projected the `(2,257 × 35,788)` DTM to `(2,257, 2)` with explained variance ratios of **65.94%** (PC1) and **4.33%** (PC2). Despite high captured variance, the four classes overlap heavily because PC1 primarily reflects document length and stopword volume rather than topical separation.
- **UMAP (`reduction_umap_17`):** Nonlinear 2D UMAP preserves local neighborhood structure and reveals tighter topical groupings than PCA, though some overlap persists between the two semantically adjacent religion newsgroups (`alt.atheism` and `soc.religion.christian`).

![PCA 2D projection of 20-newsgroups](../plots/張家瑋_agentic-pipeline_plot_reduction_pca_16.png)

![UMAP 2D projection of 20-newsgroups](../plots/張家瑋_agentic-pipeline_plot_reduction_umap_17.png)

- **Label Binarization (`binarize_2`):** After fixing `binarize_labels_tool` in `AgentDev` to fall back to `category_name` when `label` is absent, one-hot encoding produced a `(2,257, 4)` binary matrix over `['alt.atheism', 'comp.graphics', 'sci.med', 'soc.religion.christian']`.
- **Cosine Similarity (`cosine_sim_4`):** Comparing document 0 (`comp.graphics`) against cross-category document 2 (`soc.religion.christian`) yielded **0.3399** (compared to **0.3532** for within-class document 0 vs. document 1), showing that unnormalized raw counts with stopwords inflate baseline similarity across unrelated topics.
- **Sampling (`sample_5`):** `sample_data_tool(n=1000, random_state=1)` produced a 1,000-document subsample suitable for fast prototyping while retaining all four classes.

---

## 6. Key Takeaways & Limitations

1. **Stopword dominance in raw DTMs:** Retaining stopwords causes raw frequency, variance, PCA PC1 (65.94% variance), and cosine similarity to be heavily influenced by document length rather than topic semantics. TF-IDF weighting and stopword removal are essential before downstream modeling.
2. **Spearman outperforms Pearson for skewed text counts:** Rank-based Spearman correlation surfaced `graphics` (`r = 0.5211`) as the top `comp.graphics` signal, whereas linear Pearson was distorted by boilerplate headers (`thanks`, `re`, `writes`).
3. **Tool-dev feedback loop works:** Real pipeline execution caught two genuine schema edge cases (`session.labels` vs. `category_name` in `tools_filtering.py` and `tools_reduction.py`), which were resolved cleanly in `AgentDev` and verified by `pytest`.
