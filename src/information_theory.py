"""Explicit Entropy and Information Gain calculations for tree-model reporting."""

import numpy as np


def calculate_entropy(labels: np.ndarray) -> float:
    """Calculate H(S) = -sum(p_i * log2(p_i)) for a label set."""
    labels = np.asarray(labels).reshape(-1)
    if labels.size == 0:
        return 0.0

    _, counts = np.unique(labels, return_counts=True)
    probabilities = counts / labels.size
    return float(-np.sum(probabilities * np.log2(probabilities)))


def calculate_information_gain(
    parent_labels: np.ndarray,
    *child_partitions: np.ndarray,
) -> float:
    """Calculate IG = H(parent) - sum((|child| / |parent|) * H(child))."""
    parent_labels = np.asarray(parent_labels).reshape(-1)
    children = [np.asarray(child).reshape(-1) for child in child_partitions]
    if not children:
        raise ValueError("At least one child partition is required.")

    combined_children = np.concatenate(children)
    parent_classes, parent_counts = np.unique(parent_labels, return_counts=True)
    child_classes, child_counts = np.unique(combined_children, return_counts=True)
    if not np.array_equal(parent_classes, child_classes) or not np.array_equal(
        parent_counts, child_counts
    ):
        raise ValueError("Child partitions must contain exactly the parent labels.")
    if parent_labels.size == 0:
        return 0.0

    weighted_child_entropy = sum(
        (child.size / parent_labels.size) * calculate_entropy(child)
        for child in children
    )
    return float(calculate_entropy(parent_labels) - weighted_child_entropy)


def mean_root_information_gain(model, features: np.ndarray, labels: np.ndarray) -> float:
    """Measure mean root-split IG across a fitted tree or random forest."""
    features = np.asarray(features)
    labels = np.asarray(labels).reshape(-1)
    if features.ndim != 2 or features.shape[0] != labels.size:
        raise ValueError("Features must be 2D and match the number of labels.")

    estimators = getattr(model, "estimators_", None)
    if estimators is None:
        estimators = [model]

    gains = []
    for estimator in np.asarray(estimators, dtype=object).reshape(-1):
        tree = getattr(estimator, "tree_", None)
        if tree is None:
            raise TypeError("Model must be a fitted decision tree or random forest.")
        feature_index = int(tree.feature[0])
        if feature_index < 0:
            continue

        left_mask = features[:, feature_index] <= tree.threshold[0]
        if not left_mask.any() or left_mask.all():
            continue
        gains.append(
            calculate_information_gain(
                labels,
                labels[left_mask],
                labels[~left_mask],
            )
        )

    if not gains:
        raise ValueError("No usable root split found to calculate Information Gain.")
    return float(np.mean(gains))
