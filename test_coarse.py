import unittest
import torch
from coarse import Net, move, inverse
from demo import fixture


class CoarseTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def test_encoder(self):
        net = Net().eval()
        self.assertEqual(sum(p.numel() for p in net.parameters()), 67248)
        with torch.no_grad():
            out = net(torch.zeros(1, 2, 128, 128))
        self.assertEqual(tuple(out.shape), (1, 1024, 1024))
        self.assertTrue(torch.isfinite(out).all())

    def test_geometry_inverse(self):
        tf = torch.tensor([21., 0.8, 13., -16.])
        q = torch.tensor([[64., 64.], [447., 64.], [100., 200.]])
        self.assertTrue(torch.allclose(move(inverse(tf), move(tf, q)), q, atol=1e-4))

    def test_search_with_ambiguous_features(self):
        g, logits, _, truth, decoy_rows = fixture()
        peaks = logits[0].argmax(dim=-1)
        self.assertTrue((peaks[decoy_rows] != truth[decoy_rows]).all())
        result, ok = g.search(logits)
        self.assertTrue(ok)
        torch.testing.assert_close(result, torch.tensor([0., 1., 16., -16.]))

    def test_off_canvas_rejected(self):
        g, logits, *_ = fixture()
        v = g.prepared(logits, g.i16)
        _, legal = g.score(v, torch.tensor([[[0., 1., 800., 0.]]]), g.i16)
        self.assertFalse(bool(legal.item()))


if __name__ == "__main__":
    unittest.main()
