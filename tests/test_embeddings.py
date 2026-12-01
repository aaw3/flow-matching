import unittest
import torch
from models.embeddings import SinusoidalTimeEmbedding, TimeClassEmbedding


class EmbeddingTests(unittest.TestCase):
    def test_sinusoidal_shape_and_distinct_times(self):
        emb_layer = SinusoidalTimeEmbedding(dim=32)
        times = torch.tensor([0.0, 0.25, 0.5, 1.0])

        out = emb_layer(times)

        # Verify output shape and that values are finite
        self.assertEqual(out.shape, (4, 32))
        self.assertTrue(torch.isfinite(out).all())

        # Different times should produce different embeddings
        self.assertFalse(torch.allclose(out[0], out[1]))
        self.assertFalse(torch.allclose(out[1], out[3]))

    def test_sinusoidal_rejects_odd_dim(self):
        with self.assertRaises(ValueError):
            SinusoidalTimeEmbedding(dim=31)

    def test_time_class_embedding_with_labels(self):
        cond_layer = TimeClassEmbedding(emb_dim=64, num_classes=10)
        times = torch.tensor([0.5, 0.5, 0.5])
        labels = torch.tensor([0, 1, 0])

        out = cond_layer(times, labels)

        self.assertEqual(out.shape, (3, 64))
        self.assertTrue(torch.isfinite(out).all())

        # Same time and same label should match exactly
        torch.testing.assert_close(out[0], out[2])

        # Same time but different labels should differ
        self.assertFalse(torch.allclose(out[0], out[1]))

    def test_time_class_embedding_without_labels(self):
        cond_layer = TimeClassEmbedding(emb_dim=64, num_classes=10)
        times = torch.tensor([0.1, 0.9])

        out = cond_layer(times, labels=None)

        self.assertEqual(out.shape, (2, 64))
        self.assertTrue(torch.isfinite(out).all())