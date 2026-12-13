"""LLM-NRM: Bock's nominal response model extended with three per-LLM response processes.

    u_jik = s_j (a_ik theta_j + c_ik + delta_jk)              ability-driven logit
    G_ji  = sigmoid(w0 - kappa (theta_j - b_i))               fallback gate
    P_jik = softmax_k[(1 - G_ji) u_jik + G_ji rho_jk]         response distribution

theta_j is the ability of LLM j; a_ik and c_ik are the discrimination and intercept of option k of
item i; s_j is the response sharpness, delta_j the positional bias and rho_j the fallback pattern
of LLM j. b_i is a difficulty index computed from the option parameters. With s = 1, delta = 0 and
G = 0 the model is the classical NRM.

Arrays are indexed [LLM, item, option].
"""

from __future__ import annotations

import jax
import jax.numpy as jnp

COMPONENTS = ("fallback", "sharpness", "position")
EPS_A = 0.05        # floor on the slope in the difficulty index
B_CLIP = 10.0


def init_params(seed: int, N: int, J: int, K: int) -> dict:
    k1, k2, k3 = jax.random.split(jax.random.PRNGKey(seed), 3)
    return {"theta": 0.01 * jax.random.normal(k1, (N,)),
            "a": 0.01 * jax.random.normal(k2, (J, K)),
            "c": 0.01 * jax.random.normal(k3, (J, K)),
            "s": jnp.full((N,), 0.5),           # unconstrained; see sharpness()
            "delta": jnp.zeros((N, K)),
            "rho": jnp.zeros((N, K)),
            "w0": jnp.array(-1.5),
            "kappa": jnp.array(0.0)}            # unconstrained; kappa = softplus(.)


def _center_options(x, valid):
    """Sum-to-zero over the valid options of each item."""
    n_valid = valid.sum(1, keepdims=True)
    return x - (jnp.sum(x * valid, 1, keepdims=True) / n_valid) * valid


def _center(x):
    return x - x.mean(1, keepdims=True)


def sharpness(s):
    return jax.nn.softplus(s) + 0.1


def difficulty(a, c, valid, gold):
    """Difficulty index b_i: the ability at which the correct-vs-incorrect log-odds of the NRM
    crosses zero, approximated by one Newton step from theta = 0. Returns (slope, b)."""
    is_gold = jnp.arange(valid.shape[1])[None, :] == gold[:, None]
    distractor = valid & ~is_gold
    a_gold = jnp.sum(jnp.where(is_gold, a, 0.0), 1)
    c_gold = jnp.sum(jnp.where(is_gold, c, 0.0), 1)
    c_d = jnp.where(distractor, c, -1e9)
    w = jax.nn.softmax(c_d, axis=1)
    slope = a_gold - jnp.sum(w * jnp.where(distractor, a, 0.0), 1)
    b = (jax.nn.logsumexp(c_d, axis=1) - c_gold) / jnp.maximum(slope, EPS_A)
    return slope, jnp.clip(b, -B_CLIP, B_CLIP)


def response_probs(params: dict, valid, gold, ablate=()):
    """Response distribution P [N, J, K] and fallback gate G [N, J]. ``ablate`` removes any of
    COMPONENTS; removing all three gives the NRM."""
    a = _center_options(params["a"], valid)
    c = _center_options(params["c"], valid)
    theta = params["theta"]
    u = a[None] * theta[:, None, None] + c[None]
    if "position" not in ablate:
        u = u + _center(params["delta"])[:, None, :] * valid[None]
    if "sharpness" not in ablate:
        u = sharpness(params["s"])[:, None, None] * u
    if "fallback" in ablate:
        G = jnp.zeros(u.shape[:2])
        v = u
    else:
        _, b = difficulty(a, c, valid, gold)
        G = jax.nn.sigmoid(params["w0"] - jax.nn.softplus(params["kappa"]) * (theta[:, None] - b[None, :]))
        v = (1 - G[:, :, None]) * u + G[:, :, None] * _center(params["rho"])[:, None, :]
    P = jax.nn.softmax(v + jnp.where(valid, 0.0, -1e9)[None], axis=2)
    return jnp.clip(P * valid[None], 1e-9, 1.0), G


def named_params(params: dict, valid, gold) -> dict:
    """Parameters in the constrained form used in the paper (a and c sum to zero over options,
    delta and rho over positions, s and kappa positive), plus the difficulty index."""
    a = _center_options(params["a"], valid)
    c = _center_options(params["c"], valid)
    _, b = difficulty(a, c, valid, gold)
    return {"theta": params["theta"], "s": sharpness(params["s"]),
            "delta": _center(params["delta"]), "rho": _center(params["rho"]),
            "w0": params["w0"], "kappa": jax.nn.softplus(params["kappa"]),
            "a": jnp.where(valid, a, 0.0), "c": jnp.where(valid, c, 0.0), "b": b}
