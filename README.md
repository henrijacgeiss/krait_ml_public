# Krait ML

<p align="center">
  <img src="assets/krait-crate.png" alt="A krait scientist emerging from a crate" width="400">
</p>

Basic ML utilities for building and running PyTorch experiments.

[Krait](https://en.wikipedia.org/wiki/Krait) ML provides reusable neural-network blocks, discretization and attention components, experiment scheduling, metric logging, model saving, and small numerical utilities.

## Install

```bash
uv add "krait_ml @ git+https://github.com/henrijacgeiss/krait_ml_public.git"
```

Aim and Weights & Biases support are optional:

```bash
uv add "krait_ml[aim] @ git+https://github.com/henrijacgeiss/krait_ml_public.git"
uv add "krait_ml[wandb] @ git+https://github.com/henrijacgeiss/krait_ml_public.git"
```
