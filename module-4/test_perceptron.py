"""Lesson "Hands-on: implement a perceptron": watch a perceptron learn a logical function."""
import pytest

AND = [((0, 0), 0), ((0, 1), 0), ((1, 0), 0), ((1, 1), 1)]
OR = [((0, 0), 0), ((0, 1), 1), ((1, 0), 1), ((1, 1), 1)]
XOR = [((0, 0), 0), ((0, 1), 1), ((1, 0), 1), ((1, 1), 0)]


def predict(weights, bias, inputs):
    """Weighted sum plus bias, then a step activation function: 1 if the sum is above 0."""
    total = sum(w * x for w, x in zip(weights, inputs)) + bias
    return 1 if total > 0 else 0


def train(examples, learning_rate=0.1, max_epochs=20, show=False):
    """The perceptron learning rule. Returns weights, bias and the number of epochs it took (None if it never learned)."""
    weights, bias = [0.0, 0.0], 0.0
    for epoch in range(1, max_epochs + 1):
        errors = 0
        for inputs, target in examples:
            error = target - predict(weights, bias, inputs)          # +1, 0 or -1
            if error:
                errors += 1
                weights = [w + learning_rate * error * x for w, x in zip(weights, inputs)]
                bias += learning_rate * error
        if show:
            print(f"\n  epoch {epoch}: weights {weights[0]:+.1f} {weights[1]:+.1f}  bias {bias:+.1f}  errors {errors}", end="")
        if errors == 0:
            return weights, bias, epoch
    return weights, bias, None


def test_learns_and():
    weights, bias, epochs = train(AND, show=True)
    assert epochs is not None
    assert all(predict(weights, bias, x) == y for x, y in AND)


def test_learns_or():
    weights, bias, epochs = train(OR)
    assert epochs is not None
    assert all(predict(weights, bias, x) == y for x, y in OR)


def test_cannot_learn_xor():
    # No straight line separates the 1s from the 0s of XOR, so a single perceptron never gets it right.
    _, _, epochs = train(XOR, max_epochs=1000)
    assert epochs is None


@pytest.mark.parametrize("learning_rate", [0.01, 0.1, 1.0])
def test_and_is_learned_with_any_learning_rate(learning_rate):
    assert train(AND, learning_rate=learning_rate)[2] is not None
