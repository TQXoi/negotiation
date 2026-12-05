"""Option A (2026-11-24): a strong-model prior over the seller's minimum, for the fixed accept rule and FAS.

The strong model (subscription CLI, tools/ap_llm_floor_elicit_20261124.py) answers only "what is the
seller's minimum acceptable price", from the PUBLIC task information. This module turns its five
quantiles into a prior on a belief grid and provides FAS's choose() with that prior. Old modules are
not edited: framework/ap_accept_fix_20261123.choose already takes a prior array; FAS's choose does
not, so ``fas_choose`` below is FAS's choose with one added line (the prior multiplies the joint
posterior over [type, floor]).
"""
import numpy as np

from framework import ap_floor_anchored_seller_20261124 as fas

QUANTS = ('q10', 'q25', 'q50', 'q75', 'q90')
LEVELS = (.1, .25, .5, .75, .9)


def cdf_knots(q):
    """Knots of a piecewise-linear CDF through the five quantiles, with linear tails."""
    v = [float(q[k]) for k in QUANTS]
    lo = max(0., v[0]-(v[2]-v[0]))
    hi = v[4]+(v[4]-v[2])
    xs = [lo]+v+[hi]
    ys = [0.]+list(LEVELS)+[1.]
    for i in range(1, len(xs)):                  # strictly increasing knots (equal quantiles allowed in the answer)
        xs[i] = max(xs[i], xs[i-1]+1e-9*max(1., abs(xs[i-1])))
    return np.array(xs), np.array(ys)


def prior_on_grid(grid, q, eps=.05):
    """Prior weights on sorted grid points: CDF mass of each grid cell, mixed with a uniform (weight eps)."""
    grid = np.asarray(grid, float)
    xs, ys = cdf_knots(q)
    edges = np.concatenate([[grid[0]-(grid[1]-grid[0])/2], (grid[1:]+grid[:-1])/2, [grid[-1]+(grid[-1]-grid[-2])/2]])
    F = np.interp(edges, xs, ys, left=0., right=1.)
    mass = np.diff(F)
    if mass.sum() <= 1e-12:                      # the whole elicited range lies off the grid
        mass = np.zeros(len(grid))
        mass[np.argmin(np.abs(grid-float(q['q50'])))] = 1.
    mass = mass/mass.sum()
    return (1-eps)*mass+eps/len(grid)


def fas_choose(config, history, budget, t, horizon=20, scale=None, model=None, prior=None, truth=None):
    """framework.ap_floor_anchored_seller_20261124.choose with an optional prior over its floor grid.

    ``prior``: callable grid -> weights (so the caller does not need to know the grid), or None (uniform)."""
    if prior is None or truth is not None:
        return fas.choose(config, history, budget, t, horizon, scale, model, truth)
    orig = fas.posterior_joint

    def with_prior(model_, history_, scale_):
        m, w, n = orig(model_, history_, scale_)
        w = w*np.asarray(prior(m), float)[None, :]
        return m, w/w.sum(), n
    fas.posterior_joint = with_prior
    try:
        d = fas.choose(config, history, budget, t, horizon, scale, model, None)
    finally:
        fas.posterior_joint = orig
    d['cost_prior'] = 'strong_model'
    return d
