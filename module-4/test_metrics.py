"""Lesson "Metrics from a confusion matrix (K3)": calculate the metrics yourself and test them."""
import pytest


@pytest.fixture(scope="module")
def test_set(api):
    """The 40 labelled applicants with the model's probability, fetched once for all tests."""
    response = api.get(f"{api.base}/test-set", timeout=10)
    response.raise_for_status()
    return response.json()["data"]


def confusion_matrix(rows, threshold):
    """Count TP, FP, FN, TN. Positive class: repaid. Predicted positive: probability >= threshold."""
    tp = fp = fn = tn = 0
    for row in rows:
        approved = row["probability"] >= threshold
        if approved and row["repaid"]:
            tp += 1
        elif approved:
            fp += 1
        elif row["repaid"]:
            fn += 1
        else:
            tn += 1
    return tp, fp, fn, tn


@pytest.mark.parametrize("threshold", [0.3, 0.5, 0.8])
def test_my_confusion_matrix_matches_the_api(api, test_set, threshold):
    tp, fp, fn, tn = confusion_matrix(test_set, threshold)
    expected = api.get(f"{api.base}/test-set/metrics", params={"threshold": threshold}, timeout=10).json()
    assert (tp, fp, fn, tn) == (
        expected["truePositives"], expected["falsePositives"],
        expected["falseNegatives"], expected["trueNegatives"],
    )


def test_precision_and_recall_meet_the_acceptance_criteria(test_set):
    # Example acceptance criteria: at the production threshold of 0.5,
    # precision at least 0.80 and recall at least 0.65.
    tp, fp, fn, tn = confusion_matrix(test_set, 0.5)
    precision = tp / (tp + fp)
    recall = tp / (tp + fn)
    assert precision >= 0.80, f"precision {precision:.3f}"
    assert recall >= 0.65, f"recall {recall:.3f}"
