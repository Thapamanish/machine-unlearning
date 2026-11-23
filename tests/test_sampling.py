import unittest
from experiment.sampling import select


class SamplingTests(unittest.TestCase):
    def test_quota_and_reproducibility(self):
        labels = [3] * 20 + [1] * 80
        selected = select(range(100), labels, 20, 3, .5, 42, True)
        self.assertEqual(sum(labels[i] == 3 for i in selected), 10)
        self.assertEqual(len(set(selected)), 20)
        self.assertEqual(selected, select(range(100), labels, 20, 3, .5, 42, True))

    def test_shortage_and_empty_pool(self):
        labels = [3] * 2 + [1] * 10
        selected = select(range(12), labels, 10, 3, .5, 9, True)
        self.assertEqual(len(selected), 10)
        self.assertEqual(sum(labels[i] == 3 for i in selected), 2)
        self.assertEqual(select([], labels, 10, 3, .5, 9, True), [])

    def test_random_is_unstratified_and_valid(self):
        labels = [3] * 20 + [1] * 80
        picked = select(range(100), labels, 20, 3, .5, 42, False)
        self.assertEqual(len(set(picked)), 20)
        self.assertNotEqual(sum(labels[i] == 3 for i in picked), 10)

    def test_only_target_and_invalid(self):
        self.assertEqual(len(select(range(7), [3]*7, 5, 3, .5, 1, True)), 5)
        with self.assertRaises(ValueError):
            select([1, 1], [3, 3], 3, 3, .5, 1, True)

    def test_high_target_proportion_preserves_random_batch(self):
        labels = [3] * 80 + [1] * 20
        random_batch = select(range(100), labels, 32, 3, .5, 42, False)
        aware_batch = select(range(100), labels, 32, 3, .5, 42, True)
        self.assertGreater(sum(labels[i] == 3 for i in random_batch), 16)
        self.assertEqual(random_batch, aware_batch)

    def test_odd_batch_rounds_minimum_up(self):
        labels = [3] * 20 + [1] * 80
        batch = select(range(100), labels, 5, 3, .5, 42, True)
        self.assertGreaterEqual(sum(labels[i] == 3 for i in batch), 3)

if __name__ == '__main__':
    unittest.main()
