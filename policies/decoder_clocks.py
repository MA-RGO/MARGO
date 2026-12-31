"""TensorFlow wiring for the tested clock rules.

The arithmetic lives in `env.mec_offloaing_envs.decoder_clocks`. This
module only calls that code and stops the gradient. Luong attention,
the 128-wide LSTM, and the output projection are not built here.
The LSTM input grows by CLOCK_DIM because the eight clocks are
concatenated to the action embedding.
"""

import tensorflow as tf

from env.mec_offloaing_envs.decoder_clocks import (
    CLOCK_DIM,
    N_TASKS,
    apply_batch,
    clocks_batch,
)

_FINISHES = tf.TensorShape([None, N_TASKS, 7])
_FREES = tf.TensorShape([None, 7])
_CLOCKS = tf.TensorShape([None, CLOCK_DIM])


def normalized_encoder_inputs(obs):
    """Columns 1:8 divided by one scale per graph. Adjacency stays raw."""
    times = obs[:, :, 1:8]
    scale = tf.reduce_max(times, axis=[1, 2])
    scale = tf.maximum(scale, tf.constant(1e-6, dtype=obs.dtype))
    norm_times = times / scale[:, None, None]
    norm = tf.concat([obs[:, :, :1], norm_times, obs[:, :, 8:]], axis=2)
    return norm, scale


def _apply(finishes, frees, obs, step, actions):
    updated_finishes, updated_frees = tf.py_func(
        apply_batch,
        [finishes, frees, obs, tf.cast(step, tf.int32), tf.cast(actions, tf.int32)],
        [tf.float32, tf.float32],
        stateful=False,
        name="apply_resource_clocks",
    )
    updated_finishes.set_shape(_FINISHES)
    updated_frees.set_shape(_FREES)
    return updated_finishes, updated_frees


def _clocks(finishes, frees, obs, step, scale):
    clocks = tf.py_func(
        clocks_batch,
        [finishes, frees, obs, tf.cast(step, tf.int32), scale],
        tf.float32,
        stateful=False,
        name="read_resource_clocks",
    )
    clocks.set_shape(_CLOCKS)
    return tf.stop_gradient(clocks)


apply_clocks = _apply
read_clocks = _clocks


def initial_clocks(obs, scale):
    batch = tf.shape(obs)[0]
    finishes = tf.zeros([batch, N_TASKS, 7], dtype=tf.float32)
    frees = tf.zeros([batch, 7], dtype=tf.float32)
    return _clocks(finishes, frees, obs, tf.constant(0, dtype=tf.int32), scale)


def clock_sequence(obs, actions, scale):
    """Clocks before each teacher-forced action. Shape [batch, 20, 8].

    Every training graph has 20 tasks, so the loop is unrolled.
    `actions[:, t]` is the decision at row t, not the shifted input.
    """
    actions = tf.cast(actions, tf.int32)
    batch = tf.shape(obs)[0]
    finishes = tf.zeros([batch, N_TASKS, 7], dtype=tf.float32)
    frees = tf.zeros([batch, 7], dtype=tf.float32)
    columns = []
    for step in range(N_TASKS):
        columns.append(_clocks(finishes, frees, obs, step, scale))
        finishes, frees = _apply(finishes, frees, obs, step, actions[:, step])
    return tf.stop_gradient(tf.stack(columns, axis=1))


class ClockStateCell(object):
    """Carry clock tensors beside the attention state.

    This is not a Layer. A Layer name would differ for the train, sample,
    and greedy decoders, and the shared LSTM would split into three copies.
    """

    def __init__(self, cell):
        self._cell = cell

    @property
    def output_size(self):
        return self._cell.output_size

    @property
    def state_size(self):
        return (
            self._cell.state_size,
            tf.TensorShape([N_TASKS, 7]),
            tf.TensorShape([7]),
        )

    def zero_state(self, batch_size, dtype):
        inner = self._cell.zero_state(batch_size, dtype)
        finishes = tf.zeros([batch_size, N_TASKS, 7], dtype=dtype)
        frees = tf.zeros([batch_size, 7], dtype=dtype)
        return (inner, finishes, frees)

    def __call__(self, inputs, state):
        attention, finishes, frees = state
        outputs, new_attention = self._cell(inputs, attention)
        return outputs, (new_attention, finishes, frees)
