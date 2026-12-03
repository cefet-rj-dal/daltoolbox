# R ↔ Python parity verification

> **Artifacts moved.** The runnable parity scripts (Python producers, R consumers and frozen
> input CSVs) now live **in the Python port**, co-located with their guards, at
> [`pydaltoolbox/develop/parity/`](https://github.com/cefet-rj-dal/pydaltoolbox). They were
> renamed on the move: `<family>_samesplit.R` → `<family>.R` (and the `regression_diabetes_sameplit.R`
> typo fixed; the old own-split variant is kept there as `regression_diabetes_ownsplit.R`). The R
> scripts still `devtools::load_all("c:/Git/dal/daltoolbox")` — they exercise *this* R package;
> only their input/output paths point at the port. This file records the R-side specifics and the
> fixes that landed here.

The full methodology (why we do it, the taxonomy of disagreements, how to localize a defect,
threats to validity) is in `pydaltoolbox/develop/parity.md`; the cross-port uniformization
standard is `pydaltoolbox/develop/parity-uniformizacao.md`.

## Method in one paragraph

Comparing two implementations is only meaningful on **byte-for-byte identical inputs**. For each
family we freeze the input (and, for supervised cases, one split) to CSV in one language and have
**both** sides read the same file; then we compare the decision-level invariant (test metric /
selected set / partition agreement / rule set / full transformed matrix). Any gap is classified
as *exact*, *benign* (stochastic / numeric / structural), or a *real defect* to be fixed.

## Running the scripts

From the **port** repo root, run the Python producer first (it freezes the input), then the R
consumer (it reads the same CSV and loads this R package):

```sh
python develop/parity/classification_breast.py                      # writes breast_*.csv
Rscript --vanilla develop/parity/classification_breast.R            # loads daltoolbox, scores
```

| Family            | Python producer            | R consumer                 |
|-------------------|----------------------------|----------------------------|
| Regression        | (split exported once)      | `regression_diabetes.R`    |
| Classification    | `classification_breast.py` | `classification_breast.R`  |
| Clustering        | `clustering_iris.py`       | `clustering_iris.R`        |
| Feature selection | `featsel.py`               | `featsel.R`                |
| Pattern mining    | `patterns_apriori.py`      | `patterns_apriori.R`       |
| Transformations   | `transforms.py`            | `transforms.R` (+ `transforms_compare.py`) |

## Results (and the fixes that landed in this R package)

Six families verified. Most disagreements were benign (explained with evidence); the rest were
genuine defects. **Three fixes landed here, on the R side** — parity testing improved the
original package, not only the port:

- **`cla_glm.R` — prediction inversion (correctness bug).** The binomial GLM models
  `P(Y = last factor level)`, but `predict` assigned that probability to the `positive` class
  column unconditionally, inverting predictions whenever `positive` was not the last level
  (breast-cancer accuracy 0.04 instead of 0.96). Latent for years because the roxygen example
  happened to put `positive` last. Fixed by releveling the response in `fit.cla_glm`.
- **`clu_kmeans.R` — weak default.** `stats::kmeans` was left at `nstart = 1`, whose single
  random start can land in a poor local optimum (~0.67 purity on iris instead of ~0.89). Added an
  `nstart` argument (default 10), matching the robust multi-start the port uses.
- **`trans_categ_mapping.R` — output convention.** `categ_mapping` returned only the dummy
  columns (named `Speciessetosa`); it now keeps the other columns and replaces the attribute in
  place by `<attribute>_<level>` dummies, matching the port and making it safe inside a pipeline.

Defects fixed on the **port** side (no R change needed, R was the reference): decision-tree
pre-pruning (`mindev`), DBSCAN `eps` k-distance off-by-one and its elbow detector (now
reproducing `smooth.spline(df = 2)`), and PCA standardization (`prcomp`'s sample-SD, `ddof = 1`).
Benign-by-nature disagreements (documented, not fixed): CV-`lambda` lasso and binomial stepwise
under quasi-separation; and `mlxtend`'s multi-item-consequent association rules, which
`arules::apriori` does not emit by default.

The canonical back-implementations (PAM, c-means, correlation filter, forward selection, ReliefF,
SMOTE, DARA, PrefixSpan) are maintained in the Python port and backported here; their roxygen
cites the original paper and notes the backport relationship.
