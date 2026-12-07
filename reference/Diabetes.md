# Diabetes Data (Regression)

Ten baseline variables (age, sex, body mass index, average blood
pressure, and six blood serum measurements) obtained for 442 diabetes
patients, with a quantitative measure of disease progression one year
after baseline as the target.

- age: age in years

- sex: sex

- bmi: body mass index

- bp: average blood pressure

- s1: tc, total serum cholesterol

- s2: ldl, low-density lipoproteins

- s3: hdl, high-density lipoproteins

- s4: tch, total cholesterol / HDL

- s5: ltg, log of serum triglycerides level

- s6: glu, blood sugar level

- target: quantitative measure of disease progression one year after
  baseline

## Usage

``` r
data(Diabetes)
```

## Format

Regression Dataset.

## Source

The ten baseline variables and target, as distributed with scikit-learn.

## References

Efron, B., Hastie, T., Johnstone, I., and Tibshirani, R. (2004). Least
Angle Regression. Annals of Statistics, 32(2), 407-499.

## Examples

``` r
data(Diabetes)
head(Diabetes)
#>            age         sex         bmi           bp           s1          s2
#> 1  0.038075906  0.05068012  0.06169621  0.021872386 -0.044223498 -0.03482076
#> 2 -0.001882017 -0.04464164 -0.05147406 -0.026327528 -0.008448724 -0.01916334
#> 3  0.085298906  0.05068012  0.04445121 -0.005670422 -0.045599451 -0.03419447
#> 4 -0.089062939 -0.04464164 -0.01159501 -0.036656081  0.012190569  0.02499059
#> 5  0.005383060 -0.04464164 -0.03638469  0.021872386  0.003934852  0.01559614
#> 6 -0.092695478 -0.04464164 -0.04069594 -0.019441826 -0.068990650 -0.07928784
#>             s3           s4           s5           s6 target
#> 1 -0.043400846 -0.002592262  0.019907486 -0.017646125    151
#> 2  0.074411564 -0.039493383 -0.068331547 -0.092204050     75
#> 3 -0.032355932 -0.002592262  0.002861309 -0.025930339    141
#> 4 -0.036037570  0.034308859  0.022687745 -0.009361911    206
#> 5  0.008142084 -0.002592262 -0.031987639 -0.046640874    135
#> 6  0.041276824 -0.076394504 -0.041176167 -0.096346157     97
```
