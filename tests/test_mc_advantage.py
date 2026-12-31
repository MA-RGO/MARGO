"""The sampled-action gradient points away from a worse makespan."""

import os
import sys

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)

from policies.mc_advantage import reinforce_logit_grad


def check(name, cond):
    if not cond:
        raise AssertionError(name)
    print("ok", name)


def test_bad_action_is_discouraged():
    grad = reinforce_logit_grad(
        np.zeros((1, 1, 3)),
        np.array([[2]]),
        np.array([[10.0]]),
    )
    check("bad channel gets positive descent grad", grad[0, 0, 2] > 0.0)
    check("other channels get negative descent grad", np.all(grad[0, 0, :2] < 0.0))


def test_good_action_is_reinforced():
    grad = reinforce_logit_grad(
        np.zeros((1, 1, 3)),
        np.array([[0]]),
        np.array([[-10.0]]),
    )
    check("good channel gets negative descent grad", grad[0, 0, 0] < 0.0)
    check("other channels get positive descent grad", np.all(grad[0, 0, 1:] > 0.0))


def test_constant_advantage_sums_to_zero():
    logits = np.array([[[0.2, -0.4, 0.7], [1.0, 0.0, -1.0]]])
    actions = np.array([[1, 0]])
    advantages = np.array([[3.0, 3.0]])
    grad = reinforce_logit_grad(logits, actions, advantages)
    check("softmax jacobian sums to zero", np.allclose(grad.sum(axis=-1), 0.0))


if __name__ == "__main__":
    test_bad_action_is_discouraged()
    test_good_action_is_reinforced()
    test_constant_advantage_sums_to_zero()
