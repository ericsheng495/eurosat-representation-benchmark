import unittest

from eurosat.experiments.classifier import first_best


class FirstBestTest(unittest.TestCase):
    def test_float_noise_tie_keeps_the_smaller_value(self):
        # A real case: C=1e5 and C=1e6 both had 2,625 of 6,000 correct.
        self.assertEqual(first_best([0.4336666666666666, 0.43749999999999994, 0.4375]), 1)

    def test_real_difference_still_wins(self):
        self.assertEqual(first_best([0.4375, 0.4375 + 1 / 6000]), 1)
        self.assertEqual(first_best([0.1, 0.3, 0.2]), 1)

    def test_exact_tie_keeps_the_first(self):
        self.assertEqual(first_best([0.5, 0.5, 0.5]), 0)


if __name__ == '__main__':
    unittest.main()
