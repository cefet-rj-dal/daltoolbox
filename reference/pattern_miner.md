# Pattern Miner

Base class for frequent pattern and sequence mining.

## Usage

``` r
pattern_miner()
```

## Value

A `pattern_miner` object.

## Details

Pattern miners follow a lightweight Experiment Line:

- [`fit()`](https://cefet-rj-dal.github.io/daltoolbox/reference/fit.md)
  validates the mining input and stores a schema signature

- [`discover()`](https://cefet-rj-dal.github.io/daltoolbox/reference/discover.md)
  runs the mining algorithm on data compatible with that schema

- [`evaluate()`](https://cefet-rj-dal.github.io/daltoolbox/reference/evaluate.md)
  summarizes pattern quality and filtering effects

Different miners may normalize their inputs differently (for example,
item transactions versus sequence transactions), but the base contract
remains the same.

## Examples

``` r
miner <- pattern_miner()
class(miner)
#> [1] "pattern_miner" "dal_learner"   "dal_base"     
```
