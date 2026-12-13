"""Fit LLM-NRM to a response bank.

    python -m llmnrm.fit --bank results/bank --out results/llmnrm.npz

All parameters are estimated jointly by MAP with Adam. The loss per (LLM, item) cell is the
cross-entropy between the observed and the predicted option distribution, plus ``bce_weight``
times the binary cross-entropy between the predicted probability of the keyed option and whether
the LLM's top choice is the key; ability has a standard normal prior.
"""

from __future__ import annotations

import argparse

import jax
import jax.numpy as jnp
import numpy as np
import optax

from .data import Bank
from .model import COMPONENTS, init_params, named_params, response_probs


def fit(bank: Bank, train=None, steps=2500, lr=0.05, seed=0, bce_weight=2.0, ablate=()):
    """Fit on the ``train`` cells (bool [N, J]; default: every observed cell).

    Returns the predicted distributions P [N, J, K] for all cells and the raw parameters.
    """
    N, J, K = bank.shape
    valid, gold = jnp.asarray(bank.valid), jnp.asarray(bank.gold)
    p_obs = jnp.asarray(bank.probs())
    correct = jnp.asarray((bank.choices() == bank.gold[None, :]).astype(np.float32))
    train = bank.observed if train is None else (np.asarray(train, bool) & bank.observed)
    w = jnp.asarray(train.astype(np.float32))
    n_train = jnp.sum(w)
    rows, cols = jnp.arange(N)[:, None], jnp.arange(J)[None, :]

    def loss(params):
        P, _ = response_probs(params, valid, gold, ablate)
        ce = -jnp.sum(jnp.where(valid[None], p_obs * jnp.log(P), 0.0), axis=2)
        p_key = jnp.clip(P[rows, cols, gold[None, :]], 1e-6, 1 - 1e-6)
        bce = optax.sigmoid_binary_cross_entropy(jnp.log(p_key) - jnp.log1p(-p_key), correct)
        return (jnp.sum((ce + bce_weight * bce) * w) / n_train
                + jnp.sum(params["theta"] ** 2) / 2 / n_train)

    opt = optax.adam(lr)

    @jax.jit
    def step(params, state):
        value, grads = jax.value_and_grad(loss)(params)
        updates, state = opt.update(grads, state)
        return optax.apply_updates(params, updates), state, value

    params = init_params(seed, N, J, K)
    state = opt.init(params)
    for i in range(steps):
        params, state, value = step(params, state)
        if i % 500 == 0 or i == steps - 1:
            print(f"  step {i:5d}  loss {float(value):.4f}", flush=True)
    P, _ = response_probs(params, valid, gold, ablate)
    return np.asarray(P), params


def main():
    ap = argparse.ArgumentParser(description="Fit LLM-NRM to a response bank.")
    ap.add_argument("--bank", default="results/bank")
    ap.add_argument("--out", default="results/llmnrm.npz")
    ap.add_argument("--steps", type=int, default=2500)
    ap.add_argument("--lr", type=float, default=0.05)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--bce-weight", type=float, default=2.0)
    ap.add_argument("--ablate", nargs="*", default=[], choices=COMPONENTS,
                    help="components to remove (all three: the NRM)")
    a = ap.parse_args()

    bank = Bank.load(a.bank)
    print(f"{bank.shape[0]} LLMs x {bank.shape[1]} items, {int(bank.observed.sum())} observed cells")
    _, params = fit(bank, steps=a.steps, lr=a.lr, seed=a.seed, bce_weight=a.bce_weight,
                    ablate=tuple(a.ablate))
    out = named_params(params, jnp.asarray(bank.valid), jnp.asarray(bank.gold))
    np.savez(a.out, models=np.array(bank.models), items=np.array(bank.items),
             **{k: np.asarray(v) for k, v in out.items()})
    print(f"saved {a.out}")
    theta = np.asarray(out["theta"])
    for n in np.argsort(-theta):
        print(f"  {bank.models[n]:44s} theta {theta[n]:+.3f}")


if __name__ == "__main__":
    main()
