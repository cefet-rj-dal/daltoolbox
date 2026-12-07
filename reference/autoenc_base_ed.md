# Autoencoder base (encoder + decoder)

Base class for autoencoders that both encode and decode. Intended to be
subclassed by concrete implementations that learn to compress and
reconstruct inputs.

## Usage

``` r
autoenc_base_ed(input_size, encoding_size)
```

## Arguments

- input_size:

  dimensionality of the input vector

- encoding_size:

  dimensionality of the latent (encoded) vector

## Value

returns an `autoenc_base_ed` object

## Details

This base does not train or transform by itself (identity).
Implementations should override
[`fit()`](https://cefet-rj-dal.github.io/daltoolbox/reference/fit.md) to
learn parameters and
[`transform()`](https://cefet-rj-dal.github.io/daltoolbox/reference/transform.md)
to perform encode+decode.

## References

Hinton, G. E., & Salakhutdinov, R. R. (2006). Reducing the
Dimensionality of Data with Neural Networks. Science.

## Examples

``` r
# See an end‑to‑end example at:
# https://github.com/cefet-rj-dal/daltoolbox/blob/main/autoencoder/autoenc_base_ed.md
```
