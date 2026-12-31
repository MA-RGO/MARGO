"""Score-function gradient of one sampled trajectory.

Loss contribution is advantage * log pi(action). Minimizing that loss
discourages an action when the advantage is positive. The advantage is
the hard makespan minus a baseline, and the baseline is not differentiated.
"""

import numpy as np


def reinforce_logit_grad(logits, actions, advantages):
    """Derivative of sum(advantage * log pi) with respect to logits.

    logits: [batch, steps, 3]
    actions: [batch, steps] integer channel
    advantages: [batch, steps]
    """
    logits = np.asarray(logits, dtype=np.float64)
    actions = np.asarray(actions, dtype=np.int64)
    advantages = np.asarray(advantages, dtype=np.float64)
    shift = logits - np.max(logits, axis=-1, keepdims=True)
    prob = np.exp(shift)
    prob /= np.sum(prob, axis=-1, keepdims=True)
    grad = -advantages[..., None] * prob
    batch, steps = actions.shape
    rows = np.arange(batch)[:, None]
    cols = np.arange(steps)[None, :]
    grad[rows, cols, actions] += advantages
    return grad
