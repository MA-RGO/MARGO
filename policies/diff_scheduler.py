"""Straight-through makespan through the list scheduler.

Forward values use the hard action and hard max, so they match
`diff_schedule_ref.hard_makespan`. The backward pass uses a softmax
gate and a smooth max, so a channel that was not executed still gets a
derivative. No three-way rollout is scored and no winner is labeled.
"""

import tensorflow as tf

N_TASKS = 20
ADJ_COL = 28


def straight_through_makespan(obs, logits, hard_actions, gate_tau, max_tau):
    """Batch makespan in seconds. `hard_actions` is the executed channel."""
    obs = tf.cast(obs, tf.float32)
    logits = tf.cast(logits, tf.float32)
    hard_actions = tf.cast(hard_actions, tf.int32)
    batch = tf.shape(obs)[0]
    finishes = tf.zeros([batch, N_TASKS, 7], dtype=tf.float32)
    frees = tf.zeros([batch, 7], dtype=tf.float32)
    chosen = []
    for step in range(N_TASKS):
        gate = _gate(logits[:, step, :], hard_actions[:, step], gate_tau)
        ends = []
        fin_branches = []
        fre_branches = []
        for action in (0, 1, 2):
            fin, fre, end = _branch(finishes, frees, obs, step, action, max_tau)
            fin_branches.append(fin)
            fre_branches.append(fre)
            ends.append(end)
        end_stack = tf.stack(ends, axis=1)
        chosen.append(tf.reduce_sum(gate * end_stack, axis=1))
        fin_stack = tf.stack(fin_branches, axis=1)
        fre_stack = tf.stack(fre_branches, axis=1)
        finishes = tf.reduce_sum(gate[:, :, None, None] * fin_stack, axis=1)
        frees = tf.reduce_sum(gate[:, :, None] * fre_stack, axis=1)
    return _st_max_vec(tf.stack(chosen, axis=1), max_tau)


def _gate(logits, hard_action, tau):
    soft = tf.nn.softmax(logits / tau)
    hard = tf.one_hot(hard_action, 3, dtype=tf.float32)
    return hard + soft - tf.stop_gradient(soft)


def _branch(finishes, frees, obs, step, action, tau):
    times = obs[:, step, 1:8]
    t_local, t_ul, t_cpu, t_dl, t_vul, t_vcpu, t_vdl = tf.unstack(times, axis=1)
    full = _parent_max(finishes, obs, step, (0, 3, 6), tau)
    mec_data = _parent_max(finishes, obs, step, (0, 1, 6), tau)
    parent_cloud = _parent_max(finishes, obs, step, (2,), tau)
    parent_vcpu = _parent_max(finishes, obs, step, (5,), tau)
    if action == 0:
        end = _st_max2(frees[:, 0], full, tau) + t_local
        finishes = _write_finish(finishes, step, 0, end)
        frees = _write_free(frees, 0, end)
        return finishes, frees, end
    if action == 2:
        vul = _st_max2(frees[:, 4], full, tau) + t_vul
        vcpu = _st_max3(frees[:, 5], vul, parent_vcpu, tau) + t_vcpu
        vdl = _st_max2(frees[:, 6], vcpu, tau) + t_vdl
        finishes = _write_finish(finishes, step, 4, vul)
        finishes = _write_finish(finishes, step, 5, vcpu)
        finishes = _write_finish(finishes, step, 6, vdl)
        frees = _write_free(frees, 4, vul)
        frees = _write_free(frees, 5, vcpu)
        frees = _write_free(frees, 6, vdl)
        return finishes, frees, vdl
    upload = _st_max2(frees[:, 1], mec_data, tau) + t_ul
    cpu = _st_max3(frees[:, 2], upload, parent_cloud, tau) + t_cpu
    download = _st_max2(frees[:, 3], cpu, tau) + t_dl
    finishes = _write_finish(finishes, step, 1, upload)
    finishes = _write_finish(finishes, step, 2, cpu)
    finishes = _write_finish(finishes, step, 3, download)
    frees = _write_free(frees, 1, upload)
    frees = _write_free(frees, 2, cpu)
    frees = _write_free(frees, 3, download)
    return finishes, frees, download


def _parent_mask(obs, step):
    mask = tf.cast(obs[:, :, ADJ_COL + step] >= 0.5, tf.float32)
    eye = tf.one_hot(step, N_TASKS, dtype=tf.float32)
    return mask * (1.0 - eye)[None, :]


def _parent_max(finishes, obs, step, columns, tau):
    mask = _parent_mask(obs, step)
    pieces = []
    piece_mask = []
    for col in columns:
        pieces.append(finishes[:, :, col])
        piece_mask.append(mask)
    values = tf.concat(pieces, axis=1)
    masks = tf.concat(piece_mask, axis=1)
    return _st_masked_max(values, masks, tau)


def _st_masked_max(values, mask, tau):
    filled = tf.where(mask > 0.5, values, tf.zeros_like(values) - 1e6)
    hard = tf.reduce_max(filled, axis=-1)
    soft = tau * tf.reduce_logsumexp(filled / tau, axis=-1)
    has = tf.reduce_max(mask, axis=-1) > 0.5
    zeros = tf.zeros_like(hard)
    hard = tf.where(has, hard, zeros)
    soft = tf.where(has, soft, zeros)
    # Forward stays the hard max. Its derivative must be stopped, or the winner
    # gets 1 plus the smooth-max weight and that factor compounds through the queues.
    return tf.stop_gradient(hard) + soft - tf.stop_gradient(soft)


def _st_max2(a, b, tau):
    return _st_max_vec(tf.stack([a, b], axis=1), tau)


def _st_max3(a, b, c, tau):
    return _st_max_vec(tf.stack([a, b, c], axis=1), tau)


def _st_max_vec(values, tau):
    hard = tf.reduce_max(values, axis=-1)
    soft = tau * tf.reduce_logsumexp(values / tau, axis=-1)
    return tf.stop_gradient(hard) + soft - tf.stop_gradient(soft)


def _write_finish(finishes, step, col, value):
    mid = finishes[:, step, :]
    parts = []
    for index in range(7):
        parts.append(value if index == col else mid[:, index])
    mid_new = tf.stack(parts, axis=1)
    blocks = []
    if step > 0:
        blocks.append(finishes[:, :step, :])
    blocks.append(mid_new[:, None, :])
    if step + 1 < N_TASKS:
        blocks.append(finishes[:, step + 1:, :])
    return tf.concat(blocks, axis=1)


def _write_free(frees, col, value):
    parts = []
    for index in range(7):
        parts.append(value if index == col else frees[:, index])
    return tf.stack(parts, axis=1)
