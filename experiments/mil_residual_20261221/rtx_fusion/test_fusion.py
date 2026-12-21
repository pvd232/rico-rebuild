import torch

from .fusion import fuse


def test_fusion() -> None:
    torch.manual_seed(1221)
    x = torch.randn(5, 480)
    x[1, 256:368] = 0
    x[2, 368:] = 0
    x[3, 256:] = 0
    w = torch.zeros(261, 2, requires_grad=True)
    y, g = fuse(x, w)
    torch.testing.assert_close(x, y, rtol=0, atol=0)
    assert g.tolist() == [[1, 1, 1], [1, 0, 1], [1, 1, 0], [1, 0, 0], [1, 1, 1]]
    y.square().mean().backward()
    assert w.grad is not None and torch.isfinite(w.grad).all()
    assert (w.grad[:256].norm(dim=0) > 0).all()
    y, g = fuse(x, w.grad)
    assert (g[0] != g[4]).any()
    assert (y[x == 0] == 0).all()
    assert torch.equal(y[3], x[3])
    torch.testing.assert_close(y[:1], fuse(x[:1], w.grad)[0])
