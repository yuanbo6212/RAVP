"""Regression checks for the worked examples in the repository README."""
import unittest
from examples.decision_value import HISTORIES, best_count, smallest_library
from examples.delay_margin import margins


class ExampleTests(unittest.TestCase):
    def test_observation_partitions(self):
        self.assertEqual([best_count(g) for g in HISTORIES.values()], [2, 2, 6, 6])
        self.assertIsNone(smallest_library(HISTORIES["Full through 6.7 s"]))
        self.assertEqual(smallest_library(HISTORIES["Target through 6.8 s"]), (1, 4, 6))

    def test_overlapping_groups(self):
        with self.assertRaises(ValueError):
            best_count(({0, 1, 2, 3}, {3, 4, 5}))

    def test_submission_times(self):
        rows = list(margins())
        self.assertEqual(len(rows), 2)
        for row, reference in zip(rows, [(6.8, 6.8, 1.1), (1.6, 5.3, 2.6)], strict=True):
            for value, expected in zip(row[1:], reference, strict=True):
                self.assertAlmostEqual(value, expected)


if __name__ == "__main__":
    unittest.main()
