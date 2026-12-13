# DM2026 Lab 1 — Homework Report (Reddit Stock Sentiment)

**Student:** 張家瑋 (Chang Chia Wei)  
**Student ID:** 113405141  
**Track:** `homework`  
**Dataset:** `newdataset/Reddit-stock-sentiment.csv` (`text_column="text"`, `label_column="label"`)  
**Session Log:** `session_logs/homework_session.jsonl.enc`

---

## 1. Dataset Discovery, Class Imbalance & Cleaning

After discovering `Reddit-stock-sentiment.csv` in `newdataset/`, `load_dataset_tool` (`load_dataset_1`) loaded **847 Reddit posts** labeled across three sentiment polarities:

| Sentiment Class | Meaning | Raw Count | Raw Share | Clean Count (Post-Dedup) | Clean Share |
| --- | --- | ---: | ---: | ---: | ---: |
| `0.0` | Neutral | 423 | 49.94% | 391 | 48.09% |
| `-1.0` | Bearish / Negative | 315 | 37.19% | 315 | 38.75% |
| `1.0` | Bullish / Positive | 109 | 12.87% | 107 | 13.16% |
| **Total** | | **847** | **100.00%** | **813** | **100.00%** |

- **Missing values (`missing_2`):** `check_missing_tool` confirmed **0** missing or empty posts.
- **Duplicate removal (`duplicates_3`, `duplicates_4`):** `check_duplicates_tool` detected **34** duplicate-text rows (`keep=False`). Dropping them cleanly reduced the working corpus from 847 to **813 unique posts**, preventing repeated spam/reposts (and a repeated post carrying conflicting labels) from distorting term frequencies and correlations. Notably, 32 of the 34 removed rows came from neutral (`0.0`) posts and 2 from bullish (`1.0`) posts.
- **Text length distribution (`describe_5`):** Reddit posts are much shorter than Usenet articles—mean **147.19** characters, standard deviation **239.01**, median **78**, interquartile range **39–164**, minimum **1**, and maximum **2,737** characters.

![Reddit stock sentiment character length box plot by sentiment class](../plots/張家瑋_homework_plot_describe_5.png)

---

## 2. Tokenization, Document-Term Matrix & Sparsity

- **Tokenization (`tokenize_6`):** `tokenize_tool` tokenized all 813 cleaned posts (capturing casual retail-trading phrasing such as `['calls', 'on', 'retards']`).
- **Document-Term Matrix (`dtm_7`):** `build_dtm_tool` produced an `(813 × 4,313)` matrix with **16,659** non-zero entries out of **3,506,469** total elements (**99.5249% sparsity**). Even with a vocabulary nearly 8× smaller than 20-newsgroups, short social-media posts yield virtually identical extreme sparsity.
- **Term frequencies (`tf_8`):** Raw counts are led by function words (`the`: 874, `to`: 554, `and`: 471, `is`: 386, `it`: 338, `of`: 299, `in`: 278), with pronoun `he` (132) and modal `will` (127) also appearing in the top 20—reflecting forward-looking market speculation and political/macro commentary.

![Top 20 most frequent terms in Reddit stock sentiment](../plots/張家瑋_homework_plot_turn52.png)

The 20×20 raw DTM slice (`heatmap_9`) highlights the sparse, single-occurrence nature of most terms in short posts.

![20x20 raw DTM heatmap slice for Reddit corpus](../plots/張家瑋_homework_plot_heatmap_9.png)

---

## 3. Feature Filtering & Sentiment-Specific Correlations

### Variance Filtering (`variance_filter_10`)
At `threshold=0.01`, **3,823** of 4,313 terms (88.64%) were flagged for removal, leaving **490** terms with meaningful count variance. As with 20-newsgroups, raw-count variance is highest for frequent function words (`the`: 5.1346, `to`: 2.1753, `and`: 1.7837, `is`: 1.0563, `you`: 0.9818).

![Top 20 highest-variance terms in Reddit corpus](../plots/張家瑋_homework_plot_turn64.png)

### Bullish (`1.0`) vs. Bearish (`-1.0`) Vocabulary
- **Bullish Pearson (`pearson_filter_11`):** Top positive correlates for class `1.0` are `tldr` (+0.1563), `main` (+0.1563), `huge` (+0.1563), `nice` (+0.1555), `technology` (+0.1525), `potential` (+0.1320), `perfectly` (+0.1286), `major` (+0.1286), and `changing` (+0.1286)—optimistic catalysts and growth-tech framing.
- **Bullish Spearman (`spearman_filter_12`):** Rank correlation promotes `technology` to #1 (**+0.1609**), followed by `tldr` (+0.1563), `main` (+0.1563), `huge` (+0.1563), `nice` (+0.1555), `potential` (+0.1366), and `trend` (+0.1287). Because Reddit posts are short and rarely repeat a word many times, Pearson and Spearman rankings agree closely (unlike long Usenet articles where repetition skews Pearson).
- **Bearish Pearson (`pearson_filter_13`):** Top correlates for class `-1.0` reveal a striking macro-political driver: `he` (+0.1762), `his` (+0.1670), `will` (+0.1546), `trump` (+0.1506), `fuck` (+0.1337), `china` (+0.1256), `him` (+0.1222), `economy` (+0.1190), and `trade` (+0.1145). Negative retail-investor sentiment in this corpus clusters strongly around tariff/trade-war and macroeconomic anxiety rather than single-company earnings.

![Top 20 Pearson-correlated terms for bullish posts (1.0)](../plots/張家瑋_homework_plot_turn72.png)

![Top 20 Spearman-correlated terms for bullish posts (1.0)](../plots/張家瑋_homework_plot_turn80.png)

![Top 20 Pearson-correlated terms for bearish posts (-1.0)](../plots/張家瑋_homework_plot_turn88.png)

### Feature Correlation Matrix (`corr_matrix_14`)
The 20×20 Pearson correlation heatmap over the highest-variance terms shows moderate positive co-occurrence among structural words (`the`–`in`: 0.692, `the`–`and`: 0.659, `the`–`of`: 0.655), weaker than in 20-newsgroups because short social posts have lower overall length variance.

![Top 20 highest-variance feature correlation heatmap for Reddit corpus](../plots/張家瑋_homework_plot_corr_matrix_14.png)

---

## 4. Per-Sentiment Frequent Pattern Mining

Using `mine_patterns_tool` with per-class local DTMs (English stopwords removed, TF-IDF filtering, Top-K FAE with `k=30`):
- **Bearish (`-1.0`, `patterns_15`):** Extracted **30** top frequent patterns reflecting macro/trade-tension discussions.
- **Neutral (`0.0`, `patterns_16`):** Extracted **30** top frequent patterns capturing informational questions and general market chatter.
- **Bullish (`1.0`, `patterns_17`):** Extracted **30** top frequent patterns associated with optimistic stock/tech outlook.

---

## 5. Dimensionality Reduction, Binarization & Cosine Similarity

- **PCA (`reduction_pca_18`):** 2D PCA reduced `(813 × 4,313)` to `(813, 2)` explaining **26.70%** (PC1) and **5.12%** (PC2) of total variance (**31.82%** combined)—much lower than 20-newsgroups' 70.27% because short Reddit posts have higher lexical diversity relative to length. Sentiment classes overlap substantially in 2D linear space.
- **UMAP (`reduction_umap_19`):** Nonlinear 2D UMAP spreads posts into localized micro-clusters of shared phrasing/tickers, but sentiment labels remain intermixed because positive and negative posts frequently discuss the exact same tickers and macro events with opposite modifiers.

![PCA 2D projection of Reddit stock sentiment](../plots/張家瑋_homework_plot_reduction_pca_18.png)

![UMAP 2D projection of Reddit stock sentiment](../plots/張家瑋_homework_plot_reduction_umap_19.png)

- **Label Binarization (`binarize_20`):** `binarize_labels_tool` encoded the three sentiment classes (`['-1.0', '0.0', '1.0']`) into an `(813, 3)` one-hot matrix.
- **Cosine Similarity (`cosine_sim_3`, `cosine_sim_4`):** Comparing two bullish (`1.0`) posts (doc 3 vs. doc 8) yielded a cosine similarity of **0.3049**, whereas comparing bullish doc 3 against bearish (`-1.0`) doc 0 yielded **0.0585**—over **5× higher** similarity within the same sentiment polarity.

---

## 6. Key Findings & Modeling Recommendations

1. **Class imbalance matters:** Bullish posts represent only **13.2%** of the cleaned corpus vs. **48.1%** neutral and **38.8%** bearish. Downstream classifiers should use stratified splits, class weights, and macro-F1 rather than raw accuracy.
2. **Macro-political sentiment dominates bearish posts:** Unigram correlations (`trump`, `china`, `economy`, `trade`, `fuck`) show that bearish sentiment is strongly tied to macro/policy headlines, whereas bullish posts emphasize `technology`, `potential`, and `trend`.
3. **Why bag-of-words projections overlap:** Individual unigram correlations peak around `|r| ≈ 0.16–0.18` and 2D PCA/UMAP show heavy class overlap because sentiment in short finance posts depends on negation, sarcasm, and multi-word context (e.g., *"buying puts"* vs. *"buying calls"*). Bigrams/TF-IDF or pretrained financial-domain transformers (e.g., FinBERT) would substantially outperform raw unigram bag-of-words features.
