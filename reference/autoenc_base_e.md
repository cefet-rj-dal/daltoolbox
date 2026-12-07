# Autoencoder base (encoder)

Base class for encoder‑only autoencoders. Intended to be subclassed by
concrete implementations that learn a lower‑dimensional latent
representation.

## Usage

``` r
autoenc_base_e(input_size, encoding_size)
```

## Arguments

- input_size:

  dimensionality of the input vector

- encoding_size:

  dimensionality of the latent (encoded) vector

## Value

returns an `autoenc_base_e` object

## Details

This base does not train or transform by itself (identity).
Implementations should override
[`fit()`](https://cefet-rj-dal.github.io/daltoolbox/reference/fit.md) to
learn parameters and
[`transform()`](https://cefet-rj-dal.github.io/daltoolbox/reference/transform.md)
to output the encoded representation.

## References

Hinton, G. E., & Salakhutdinov, R. R. (2006). Reducing the
Dimensionality of Data with Neural Networks. Science.

## Examples

``` r
# See an end‑to‑end example at:
# https://github.com/cefet-rj-dal/daltoolbox/blob/main/autoencoder/autoenc_base_e.md
```
