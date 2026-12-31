"""Resource clocks the decoder sees after each decision.

Parents are the incoming edges in the ranked adjacency (observation
columns 28:48). Those are the same edges the scheduler uses. The six
padded predecessor-id slots are not used here, because they keep at
most six parents and only parents with a smaller task id.

Finish rows are indexed by decoder step, which is the ranked row, not
by the raw task id. Column order of a finish row:

    0 local, 1 MEC upload, 2 MEC CPU, 3 MEC download,
    4 V2V upload, 5 V2V CPU, 6 V2V download

The eight clocks fed to the next step are the seven free times plus the
full parent-ready time (local finish, MEC download, or V2V download).
They are divided by one scale per graph: the max of service columns 1:8.
A queue can be longer than that max, so a clock may be greater than 1.
"""

import numpy as np

N_TASKS = 20
CLOCK_DIM = 8
ADJ_COL = 28
_TIME = slice(1, 8)


def _as_batch(obs):
    obs = np.asarray(obs, dtype=np.float64)
    if obs.ndim == 2:
        return obs[None, ...], True
    if obs.ndim != 3:
        raise ValueError("obs must be [tasks, features] or [batch, tasks, features]")
    return obs, False


def graph_time_scale(obs):
    """Max of the seven service columns. One number per graph, at least 1e-6."""
    batched, single = _as_batch(obs)
    scale = batched[:, :, _TIME].reshape(batched.shape[0], -1).max(axis=1)
    scale = np.maximum(scale, 1e-6)
    if single:
        return float(scale[0])
    return scale


def normalize_time_columns(obs):
    """Divide columns 1:8 by the graph scale. Every other column stays."""
    batched, single = _as_batch(obs)
    scale = graph_time_scale(batched)
    out = np.array(batched, dtype=np.float64, copy=True)
    out[:, :, _TIME] = batched[:, :, _TIME] / scale[:, None, None]
    if single:
        return out[0], float(scale[0])
    return out, scale


def _parents(obs, step):
    column = ADJ_COL + int(step)
    parents = []
    width = obs.shape[0]
    for source in range(width):
        if source != int(step) and obs[source, column] >= 0.5:
            parents.append(source)
    return parents


def _from_parents(finishes, parents, columns):
    if not parents:
        return 0.0
    return max(max(float(finishes[source, col]) for col in columns) for source in parents)


def apply_decision(finishes, frees, obs, step, action):
    """Apply one decision. `step` is the ranked row. Returns copies."""
    finishes = np.array(finishes, dtype=np.float64, copy=True)
    frees = np.array(frees, dtype=np.float64, copy=True)
    step = int(step)
    row = obs[step]
    parents = _parents(obs, step)
    t_local, t_ul, t_cpu, t_dl, t_vul, t_vcpu, t_vdl = [float(v) for v in row[_TIME]]
    full = _from_parents(finishes, parents, (0, 3, 6))
    mec_data = _from_parents(finishes, parents, (0, 1, 6))
    parent_cloud = _from_parents(finishes, parents, (2,))
    parent_vcpu = _from_parents(finishes, parents, (5,))
    action = int(action)
    if action == 0:
        end = max(float(frees[0]), full) + t_local
        finishes[step, 0] = end
        frees[0] = end
    elif action == 2:
        vul = max(float(frees[4]), full) + t_vul
        vcpu = max(float(frees[5]), vul, parent_vcpu) + t_vcpu
        vdl = max(float(frees[6]), vcpu) + t_vdl
        finishes[step, 4] = vul
        finishes[step, 5] = vcpu
        finishes[step, 6] = vdl
        frees[4] = vul
        frees[5] = vcpu
        frees[6] = vdl
    else:
        upload = max(float(frees[1]), mec_data) + t_ul
        cpu = max(float(frees[2]), upload, parent_cloud) + t_cpu
        download = max(float(frees[3]), cpu) + t_dl
        finishes[step, 1] = upload
        finishes[step, 2] = cpu
        finishes[step, 3] = download
        frees[1] = upload
        frees[2] = cpu
        frees[3] = download
    return finishes, frees


def _finish_column(action):
    action = int(action)
    if action == 0:
        return 0
    if action == 2:
        return 6
    return 3


def raw_clocks(obs, actions):
    """Seven free times and parent-ready, in seconds, before each action."""
    batched, single = _as_batch(obs)
    actions = np.asarray(actions)
    if single:
        actions = actions[None, ...]
    batch, steps, _ = batched.shape
    out = np.zeros((batch, steps, CLOCK_DIM), dtype=np.float64)
    for b in range(batch):
        finishes = np.zeros((steps, 7), dtype=np.float64)
        frees = np.zeros(7, dtype=np.float64)
        for step in range(steps):
            parents = _parents(batched[b], step)
            ready = _from_parents(finishes, parents, (0, 3, 6))
            out[b, step, :7] = frees
            out[b, step, 7] = ready
            finishes, frees = apply_decision(finishes, frees, batched[b], step, actions[b, step])
    if single:
        return out[0]
    return out


def clock_inputs(obs, actions):
    """`raw_clocks` divided by the same scale as `normalize_time_columns`."""
    raw = raw_clocks(obs, actions)
    scale = graph_time_scale(obs)
    if raw.ndim == 2:
        return raw / scale
    return raw / scale[:, None, None]


def ready_times(obs, actions):
    """Finish time of the chosen channel at each ranked row."""
    batched, single = _as_batch(obs)
    actions = np.asarray(actions)
    if single:
        actions = actions[None, ...]
    batch, steps, _ = batched.shape
    out = np.zeros((batch, steps), dtype=np.float64)
    for b in range(batch):
        finishes = np.zeros((steps, 7), dtype=np.float64)
        frees = np.zeros(7, dtype=np.float64)
        for step in range(steps):
            finishes, frees = apply_decision(
                finishes, frees, batched[b], step, actions[b, step])
            out[b, step] = finishes[step, _finish_column(actions[b, step])]
    if single:
        return out[0]
    return out


def apply_batch(finishes, frees, obs, step, actions):
    """Batch form used by the TensorFlow decoder. Returns float32."""
    finishes = np.asarray(finishes, dtype=np.float64)
    frees = np.asarray(frees, dtype=np.float64)
    obs = np.asarray(obs, dtype=np.float64)
    actions = np.asarray(actions).reshape(-1)
    step = int(np.asarray(step).reshape(-1)[0])
    out_finishes = np.zeros(finishes.shape, dtype=np.float32)
    out_frees = np.zeros(frees.shape, dtype=np.float32)
    for b in range(finishes.shape[0]):
        updated_finishes, updated_frees = apply_decision(
            finishes[b], frees[b], obs[b], step, actions[b])
        out_finishes[b] = updated_finishes
        out_frees[b] = updated_frees
    return out_finishes, out_frees


def clocks_batch(finishes, frees, obs, step, scale):
    """Batch of eight clocks for one decoder step, already scaled."""
    finishes = np.asarray(finishes, dtype=np.float64)
    frees = np.asarray(frees, dtype=np.float64)
    obs = np.asarray(obs, dtype=np.float64)
    scale = np.asarray(scale, dtype=np.float64).reshape(-1)
    step = int(np.asarray(step).reshape(-1)[0])
    out = np.zeros((finishes.shape[0], CLOCK_DIM), dtype=np.float32)
    for b in range(finishes.shape[0]):
        parents = _parents(obs[b], step)
        ready = _from_parents(finishes[b], parents, (0, 3, 6))
        raw = np.concatenate([frees[b], [ready]])
        out[b] = raw / scale[b]
    return out
