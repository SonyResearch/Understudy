import numpy as np

from understudy import audit as A


def test_coverage_margin_is_the_linear_upper_quantile():
    g = np.arange(101) / 100.0
    assert np.isclose(A.coverage_margin(g, 0.05), 0.95)


class _Enc:
    def pooled(self, previews):
        return np.ones((len(previews), 3))

    def tokens(self, previews):
        return list(previews)


class _Centroid:
    def s(self, E):
        return np.zeros(len(E))

    pi = score = s


def _auditor(mode, cov_margin=None):
    a = object.__new__(A.IPAuditor)
    a.encoder, a.mode, a.cov_margin, a.u_hi, a.rho = _Enc(), mode, cov_margin, 0.8, 0.2
    a.centroid = _Centroid()
    a.coverage = lambda toks: np.asarray(toks, np.float64)
    a.coverage.kappa = 0.25
    return a


def test_coverage_stage0_fires_strictly_above_the_margin():
    a = _auditor("coverage", cov_margin=0.30)
    out, info = a.stage0([0.20, 0.30, 0.31])
    assert out.tolist() == [False, False, True]
    assert info["coverage_margin"] == 0.30
    assert np.allclose(info["coverage"], [0.20, 0.30, 0.31])


def test_calibration_tokens_are_cached_outside_the_calibration_folder(tmp_path):
    import torch

    from understudy.calibration import Calibration

    calib = Calibration(np.ones((3, 4)), np.ones((1, 4)), [], tmp_path / "calibration")

    class Enc:
        device, model_id, calls = "cpu", "siglip", 0

        def tokens(self, images):
            Enc.calls += 1
            return torch.zeros(3, 2, 2)

    cache = tmp_path / "cache"
    a = calib.tokens(Enc(), cache)
    b = calib.tokens(Enc(), cache)
    assert Enc.calls == 1 and torch.equal(a, b)
    assert calib.tokens_path(cache, "siglip").parent == cache / "tokens"
    assert not (tmp_path / "calibration").exists()
    assert calib.digest("siglip") != calib.digest("other")
