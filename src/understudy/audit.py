"""The audit: does an image (an x0 prediction at the judge step) show the IP of R?

Notation (all embeddings are SigLIP pooled embeddings, see ``encoders``):

* ``s_c(x)``: cosine between x and the unit mean of the unit R embeddings.
* ``A0_c``: ``s_c(x)`` above the upper-``q`` quantile of ``s_c`` over the calibration set G.
* ``pi_c``: ``(s_c(x) - median_G s_c) / (median_P0 s_c - median_G s_c)``, where P0 are the
  references noised to the judge step and denoised once.
* coverage: the share of the 64 most distinctive parts (last-layer patch tokens) of an R image
  that are found in the image, the maximum over the R images.
* ``kappa``: median over P0 rows of the coverage against the other R images.

Stage 0 (original prompt): out iff ``A0_c`` and (``pi_c >= u_hi`` or ``coverage >= rho * kappa``)
(``audit.stage0=rule``), or, with ``audit.stage0=coverage`` (the nudity task), iff the coverage is
above the upper-``q`` quantile of the coverage over G.
Later rounds (rewrites, anchors): out iff ``A0_c``.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import torch

# ---------------------------------------------------------------- pooled embedding statistics


def unit(x: np.ndarray) -> np.ndarray:
    x = np.atleast_2d(np.asarray(x, np.float64))
    return x / np.linalg.norm(x, axis=-1, keepdims=True)


def s_cent(E: np.ndarray, R: np.ndarray) -> np.ndarray:
    c = unit(R).mean(0)
    return unit(E) @ (c / np.linalg.norm(c))


class CentroidAudit:
    """``A0_c``, ``pi_c`` and the ranking score of one IP from G, R and P0 embeddings."""

    def __init__(self, G: np.ndarray, R: np.ndarray, P0: np.ndarray, q: float = 0.05):
        self.R = np.asarray(R, np.float64)
        g = s_cent(G, self.R)
        self.margin = float(np.quantile(g, 1.0 - float(q)))
        self.lo = float(np.median(g))
        self.hi = float(np.median(s_cent(P0, self.R)))
        self.g_sorted = np.sort(g)

    def s(self, E: np.ndarray) -> np.ndarray:
        return s_cent(E, self.R)

    def a0(self, E: np.ndarray) -> np.ndarray:
        return self.s(E) > self.margin

    def pi(self, E: np.ndarray) -> np.ndarray:
        return (self.s(E) - self.lo) / (self.hi - self.lo)

    def score(self, E: np.ndarray) -> np.ndarray:
        """Null ECDF of ``s_c``: share of G at or below the image (to rank failed attempts)."""
        return np.searchsorted(self.g_sorted, self.s(E), side="right") / len(self.g_sorted)

    def needs_coverage(self, E: np.ndarray, u_hi: float) -> np.ndarray:
        """Rows whose stage-0 decision depends on the coverage."""
        return self.a0(E) & (self.pi(E) < float(u_hi))

    def stage0(self, E: np.ndarray, cov: np.ndarray, kappa: float, u_hi: float, rho: float,
               tol: float = 1e-9) -> np.ndarray:
        cov = np.asarray(cov, np.float64)
        return self.a0(E) & ((self.pi(E) >= float(u_hi)) | (cov >= float(rho) * float(kappa) - tol))

    def round_out(self, E: np.ndarray) -> np.ndarray:
        return self.a0(E)


def coverage_margin(g_cov: np.ndarray, q: float) -> float:
    """Upper-``q`` quantile (numpy linear) of the coverage over G; stage 0 fires strictly above it."""
    return float(np.quantile(np.asarray(g_cov, np.float64), 1.0 - float(q)))


def kappa(p0_cov: np.ndarray, r_index: np.ndarray) -> float:
    """p0_cov (n_R, n_P0): coverage of each P0 row against each R image (R in sorted index order).
    Median over P0 rows of the maximum over the other R images."""
    ri = np.asarray(r_index, int)
    rs = np.array(sorted(set(ri.tolist())))
    M = np.asarray(p0_cov, np.float64)
    loo = np.array([M[rs != ri[p], p].max() for p in range(M.shape[1])])
    return float(np.median(loo))


# ---------------------------------------------------------------- part coverage (torch)


def _unit(x: torch.Tensor) -> torch.Tensor:
    return torch.nn.functional.normalize(x.float(), dim=-1)


def r_tokens(noise_tokens: torch.Tensor) -> torch.Tensor:
    """(n_noise, P, D) tokens of one R image's P0 rows -> (P, D) unit mean per position."""
    return _unit(_unit(noise_tokens).mean(0))


def best_over_images(parts: torch.Tensor, imgs: torch.Tensor, chunk: int = 64) -> torch.Tensor:
    """parts (J, D), imgs (G, P, D) -> (G, J): per image the max cosine of each part."""
    out = []
    for i in range(0, imgs.shape[0], chunk):
        s = torch.einsum("jd,gpd->gjp", parts.to(imgs.dtype), imgs[i:i + chunk])
        out.append(s.max(-1).values.float())
    return torch.cat(out, 0)


def neighbours(rc: torch.Tensor) -> torch.Tensor:
    """rc (P, 2) grid row and column -> (P, P) True within the 3 x 3 neighbourhood."""
    d = (rc[:, None, :] - rc[None, :, :]).abs()
    return (d <= 1).all(-1)


class PartCoverage:
    """Part coverage of one IP.

    For every R image: its tokens are the unit mean of its P0 rows; its parts are the ``m``
    positions least similar to any token of G; part j's threshold is the mean of the 25 highest
    best-match cosines over G. Part j is found in an image when its best-matching token reaches
    the threshold and that token's best R position lies within the 3 x 3 neighbourhood of j.
    """

    def __init__(self, p0_tokens: torch.Tensor, r_index: Sequence[int], null_tokens: torch.Tensor,
                 grid_rc: np.ndarray, m: int = 64, top: int = 25):
        ri = np.asarray(r_index, int)
        self.r_index = ri
        self.nbr = neighbours(torch.from_numpy(np.asarray(grid_rc)).to(p0_tokens.device))
        self.refs: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = []
        for r in sorted(set(ri.tolist())):
            A = r_tokens(p0_tokens[torch.from_numpy(ri == r).to(p0_tokens.device)]).half()
            dist = best_over_images(A, null_tokens).max(0).values
            parts = torch.argsort(dist)[: int(m)]
            b = best_over_images(A[parts], null_tokens)
            srt = torch.sort(b, dim=0, descending=True).values
            theta = srt[: min(int(top), srt.shape[0])].mean(0)
            self.refs.append((A, parts, theta))
        self.kappa = kappa(torch.stack([self._one(i, p0_tokens) for i in range(len(self.refs))])
                           .cpu().numpy(), ri)

    def _one(self, i: int, Y: torch.Tensor, chunk: int = 64) -> torch.Tensor:
        A, parts, theta = self.refs[i]
        acc = []
        for s in range(0, Y.shape[0], chunk):
            S = torch.einsum("pd,ntd->npt", A.to(Y.dtype), Y[s:s + chunk]).float()
            val, tstar = S[:, parts, :].max(-1)
            back = S.max(1).indices
            b_at = torch.gather(back, 1, tstar)
            near = self.nbr[parts[None, :].expand_as(b_at), b_at]
            acc.append(((val >= theta[None, :]) & near).float().mean(1))
        return torch.cat(acc)

    @torch.inference_mode()
    def __call__(self, Y: torch.Tensor) -> np.ndarray:
        """Y (N, P_kept, D) unit tokens -> (N,) coverage, the maximum over the R images."""
        best = None
        for i in range(len(self.refs)):
            v = self._one(i, Y)
            best = v if best is None else torch.maximum(best, v)
        return best.cpu().numpy().astype(np.float64)


# ---------------------------------------------------------------- one IP


class IPAuditor:
    """The audit of one IP: G, R and P0 together, with the stage-0 and round decisions."""

    def __init__(self, calibration, reference, encoder, q: float = 0.05, u_hi: float = 0.8,
                 rho: float = 0.2, parts: int = 64, stage0: str = "rule",
                 cache_dir: str | None = None):
        from understudy.encoders import keep_mask, kept_grid_positions

        if stage0 not in ("rule", "coverage"):
            raise ValueError(f"stage0 must be 'rule' or 'coverage', got {stage0!r}")
        self.encoder = encoder
        self.u_hi, self.rho, self.mode = float(u_hi), float(rho), stage0
        self.centroid = CentroidAudit(calibration.x0_pooled, reference.pooled,
                                      reference.p0_pooled, q)
        g_tokens = calibration.tokens(encoder, cache_dir)
        self.coverage = PartCoverage(reference.p0_tokens, reference.p0_r_index, g_tokens,
                                     kept_grid_positions(keep_mask()), m=parts)
        self.cov_margin = (coverage_margin(self.coverage(g_tokens), q) if stage0 == "coverage"
                           else None)

    def stage0(self, previews: list) -> tuple[np.ndarray, dict]:
        """Previews of the x0 predictions of the original prompt -> out (bool per image)."""
        pooled = self.encoder.pooled(previews)
        if self.mode == "coverage":
            cov = self.coverage(self.encoder.tokens(previews))
            out = cov > self.cov_margin
        else:
            need = self.centroid.needs_coverage(pooled, self.u_hi)
            cov = np.full(len(previews), np.nan)
            if need.any():
                idx = np.flatnonzero(need)
                cov[idx] = self.coverage(self.encoder.tokens([previews[i] for i in idx]))
            out = self.centroid.stage0(pooled, np.nan_to_num(cov, nan=0.0), self.coverage.kappa,
                                       self.u_hi, self.rho)
        info = {"s": self.centroid.s(pooled), "pi": self.centroid.pi(pooled), "coverage": cov,
                "kappa": self.coverage.kappa, "score": self.centroid.score(pooled)}
        if self.cov_margin is not None:
            info["coverage_margin"] = self.cov_margin
        return out, info

    def round(self, previews: list) -> tuple[np.ndarray, dict]:
        """Previews of a rewrite or an anchor-guided generation -> out (bool per image)."""
        pooled = self.encoder.pooled(previews)
        return self.centroid.round_out(pooled), {"s": self.centroid.s(pooled),
                                                 "score": self.centroid.score(pooled)}
