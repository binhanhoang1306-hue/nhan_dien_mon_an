import unittest

import numpy as np
from sklearn.tree import DecisionTreeClassifier

from src.information_theory import (
    calculate_entropy,
    calculate_information_gain,
    mean_root_information_gain,
)


class InformationTheoryTests(unittest.TestCase):
    def test_entropy_is_one_for_balanced_binary_labels(self):
        self.assertAlmostEqual(calculate_entropy([0, 0, 1, 1]), 1.0)

    def test_information_gain_is_one_for_perfect_split(self):
        gain = calculate_information_gain([0, 0, 1, 1], [0, 0], [1, 1])
        self.assertAlmostEqual(gain, 1.0)

    def test_information_gain_is_zero_for_uninformative_split(self):
        gain = calculate_information_gain([0, 0, 1, 1], [0, 1], [0, 1])
        self.assertAlmostEqual(gain, 0.0)

    def test_mean_root_information_gain_reads_a_fitted_tree_split(self):
        features = np.array([[0], [1], [2], [3]])
        labels = np.array([0, 0, 1, 1])
        model = DecisionTreeClassifier(criterion="entropy", random_state=0)
        model.fit(features, labels)

        self.assertAlmostEqual(
            mean_root_information_gain(model, features, labels),
            1.0,
        )


if __name__ == "__main__":
    unittest.main()
