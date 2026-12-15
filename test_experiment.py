import unittest

import numpy as np

from experiment import partition, select_threshold
from phantom import dataset, motion_ghost


class ExperimentTests(unittest.TestCase):
    def test_subjects_are_disjoint(self):
        groups = partition(41)
        self.assertEqual([len(g) for g in groups], [100, 30, 30])
        self.assertEqual(len(set(np.concatenate(groups))), 160)

    def test_pairs_and_repeatability(self):
        images, labels, ids = dataset([7, 8], 41)
        np.testing.assert_array_equal(images, dataset([7, 8], 41)[0])
        np.testing.assert_array_equal(labels, np.tile([0, 1], 6))
        np.testing.assert_array_equal(ids, np.repeat([7, 8], 6))
        self.assertTrue(np.isfinite(images).all())
        self.assertFalse(np.array_equal(images[0], images[6]))

    def test_zero_motion_preserves_magnitude(self):
        image = np.random.default_rng(3).uniform(size=(32, 32))
        np.testing.assert_allclose(motion_ghost(image, 0), image, atol=1e-12)
        self.assertFalse(np.allclose(motion_ghost(image, 3), image))

    def test_threshold_separates_validation_examples(self):
        y = np.array([0, 1, 0, 1])
        scores = np.array([0.2, 0.5, 0.3, 0.7])
        np.testing.assert_array_equal(scores >= select_threshold(y, scores), y)


if __name__ == '__main__':
    unittest.main()
