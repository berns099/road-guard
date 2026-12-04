# Hypothesis summary (macro scenario AP, test, selected checkpoint)

## unet
- H1 teacher > baseline: 5/6 runs, mean gap +0.034
- H2 student > baseline: 4/6 runs, mean gap +0.015

| family | S-B seed 42 | S-B seed 43 | ahead in both seeds |
|---|---|---|---|
| special | +0.0186 | -0.0182 | no |
| home | -0.0108 | +0.0077 | no |
| animal | +0.0568 | +0.0389 | yes |

## segformer
- H1 teacher > baseline: 6/6 runs, mean gap +0.023
- H2 student > baseline: 5/6 runs, mean gap +0.022

| family | S-B seed 42 | S-B seed 43 | ahead in both seeds |
|---|---|---|---|
| special | -0.0147 | +0.0233 | no |
| home | +0.0145 | +0.0570 | yes |
| animal | +0.0135 | +0.0382 | yes |

Overall student - baseline: 9/12 runs, mean gap +0.019
