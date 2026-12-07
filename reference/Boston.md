# Boston Housing Data (Regression)

housing values in suburbs of Boston.

- crim: per capita crime rate by town.

- zn: proportion of residential land zoned for lots over 25,000 sq.ft.

- indus: proportion of non-retail business acres per town

- chas: Charles River dummy variable (= 1 if tract bounds)

- nox: nitric oxides concentration (parts per 10 million)

- rm: average number of rooms per dwelling

- age: proportion of owner-occupied units built prior to 1940

- dis: weighted distances to five Boston employment centres

- rad: index of accessibility to radial highways

- tax: full-value property-tax rate per \$10,000

- ptratio: pupil-teacher ratio by town

- black: 1000(Bk - 0.63)^2 where Bk is the proportion of blacks by town

- lstat: percentage of lower status of the population

- medv: Median value of owner-occupied homes in \$1000's

## Usage

``` r
data(Boston)
```

## Format

Regression Dataset.

## Source

This dataset was obtained from the MASS library.

## References

Creator: Harrison, D. and Rubinfeld, D.L. Hedonic prices and the demand
for clean air, J. Environ. Economics & Management, vol.5, 81-102, 1978.

## Examples

``` r
data(Boston)
head(Boston)
#>      crim zn indus chas   nox    rm  age    dis rad tax ptratio  black lstat
#> 1 0.00632 18  2.31    0 0.538 6.575 65.2 4.0900   1 296    15.3 396.90  4.98
#> 2 0.02731  0  7.07    0 0.469 6.421 78.9 4.9671   2 242    17.8 396.90  9.14
#> 3 0.02729  0  7.07    0 0.469 7.185 61.1 4.9671   2 242    17.8 392.83  4.03
#> 4 0.03237  0  2.18    0 0.458 6.998 45.8 6.0622   3 222    18.7 394.63  2.94
#> 5 0.06905  0  2.18    0 0.458 7.147 54.2 6.0622   3 222    18.7 396.90  5.33
#> 6 0.02985  0  2.18    0 0.458 6.430 58.7 6.0622   3 222    18.7 394.12  5.21
#>   medv
#> 1 24.0
#> 2 21.6
#> 3 34.7
#> 4 33.4
#> 5 36.2
#> 6 28.7
```
