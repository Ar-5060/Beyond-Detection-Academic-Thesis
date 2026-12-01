"""
lpa.py
------
Latent Profile Analysis with the classic 'equal variances, zero covariances'
specification (tidyLPA model 1 / mclust 'EEI'), fitted by the EM algorithm
with many random starts. Implemented here so the project needs no R.

Why EEI: the BFAS component means have strong floor effects (11-24% of students
score exactly 1 on a component). Class-specific variances (sklearn 'diag') then
collapse to ~0 for 'all-ones' classes and the likelihood becomes degenerate.
Sharing one variance vector across profiles prevents this.
"""
from __future__ import annotations

import numpy as np
from scipy.special import logsumexp


class LPA_EEI:
    def __init__(self, n_profiles: int, n_starts: int = 20, max_iter: int = 1000,
                 tol: float = 1e-7, random_state: int = 0, var_floor: float = 1e-4):
        self.k = n_profiles
        self.n_starts = n_starts
        self.max_iter = max_iter
        self.tol = tol
        self.random_state = random_state
        self.var_floor = var_floor

    # -- helpers --------------------------------------------------------------
    def _log_dens(self, X, mu, var, w):
        # log N(x | mu_k, diag(var)) + log w_k   -> (n, k)
        d = X.shape[1]
        const = -0.5 * (d * np.log(2 * np.pi) + np.log(var).sum())
        sq = ((X[:, None, :] - mu[None, :, :]) ** 2 / var[None, None, :]).sum(axis=2)
        return const - 0.5 * sq + np.log(w)[None, :]

    def _em(self, X, mu, var, w):
        ll_old = -np.inf
        for it in range(self.max_iter):
            ld = self._log_dens(X, mu, var, w)
            lse = logsumexp(ld, axis=1)
            ll = lse.sum()
            R = np.exp(ld - lse[:, None])
            nk = R.sum(axis=0) + 1e-12
            w = nk / len(X)
            mu = (R.T @ X) / nk[:, None]
            var = (R[:, :, None] * (X[:, None, :] - mu[None, :, :]) ** 2).sum(axis=(0, 1)) / len(X)
            var = np.maximum(var, self.var_floor)
            if ll - ll_old < self.tol * abs(ll):
                break
            ll_old = ll
        return ll, mu, var, w

    def fit(self, X):
        X = np.asarray(X, float)
        n, d = X.shape
        rng = np.random.default_rng(self.random_state)
        best = None
        for s in range(self.n_starts):
            if self.k == 1:
                mu = X.mean(axis=0, keepdims=True)
            elif s % 2 == 0:   # k-means++ style seeding
                idx = [rng.integers(n)]
                for _ in range(1, self.k):
                    dist = np.min(((X[:, None, :] - X[idx][None]) ** 2).sum(2), axis=1)
                    idx.append(rng.choice(n, p=dist / dist.sum()))
                mu = X[idx].copy()
            else:              # random partition
                lab = rng.integers(self.k, size=n)
                mu = np.vstack([X[lab == j].mean(0) if (lab == j).any() else X[rng.integers(n)]
                                for j in range(self.k)])
            var = X.var(axis=0)
            w = np.full(self.k, 1 / self.k)
            ll, mu, var, w = self._em(X, mu, var, w)
            if best is None or ll > best[0]:
                best = (ll, mu, var, w)
        self.loglik_, self.means_, self.var_, self.weights_ = best
        self.n_obs_ = n
        self.n_params_ = (self.k - 1) + self.k * d + d
        return self

    def predict_proba(self, X):
        ld = self._log_dens(np.asarray(X, float), self.means_, self.var_, self.weights_)
        return np.exp(ld - logsumexp(ld, axis=1)[:, None])

    def predict(self, X):
        return self.predict_proba(X).argmax(axis=1)

    def sample(self, n, rng):
        comp = rng.choice(self.k, size=n, p=self.weights_)
        return self.means_[comp] + rng.standard_normal((n, self.means_.shape[1])) * np.sqrt(self.var_)

    # -- fit statistics --------------------------------------------------------
    def stats(self, X):
        n = self.n_obs_
        p = self.n_params_
        ll = self.loglik_
        out = {"k": self.k, "loglik": ll, "n_params": p,
               "AIC": -2 * ll + 2 * p,
               "BIC": -2 * ll + p * np.log(n),
               "aBIC": -2 * ll + p * np.log((n + 2) / 24)}
        if self.k > 1:
            P = self.predict_proba(X)
            ent = -(P * np.log(np.clip(P, 1e-300, 1))).sum()
            out["entropy"] = 1 - ent / (n * np.log(self.k))
            lab = P.argmax(1)
            shares = np.bincount(lab, minlength=self.k) / n
            out["smallest_class_share"] = shares.min()
            out["min_avg_posterior"] = min(P[lab == j, j].mean() for j in range(self.k) if (lab == j).any())
        else:
            out["entropy"] = np.nan
            out["smallest_class_share"] = 1.0
            out["min_avg_posterior"] = 1.0
        return out
