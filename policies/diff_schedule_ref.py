"""Hard list scheduler used to check the differentiable port.

The forward pass of the straight-through scheduler must match this.
`step` is the ranked row. Service times are observation columns 1:8.
"""

import numpy as np

from env.mec_offloaing_envs.decoder_clocks import apply_decision

N_TASKS = 20
ADJ_COL = 28


def _parents(obs, step):
    column = ADJ_COL + int(step)
    return [
        source for source in range(obs.shape[0])
        if source != int(step) and obs[source, column] >= 0.5
    ]


def _parent_max(finishes, parents, columns):
    if not parents:
        return 0.0
    return max(max(float(finishes[source, col]) for col in columns) for source in parents)


def branch_update(finishes, frees, obs, step, action):
    """One hard decision. Same arithmetic as `apply_decision`."""
    finishes = np.array(finishes, dtype=np.float64, copy=True)
    frees = np.array(frees, dtype=np.float64, copy=True)
    step = int(step)
    action = int(action)
    row = obs[step]
    parents = _parents(obs, step)
    t_local, t_ul, t_cpu, t_dl, t_vul, t_vcpu, t_vdl = [float(v) for v in row[1:8]]
    full = _parent_max(finishes, parents, (0, 3, 6))
    mec_data = _parent_max(finishes, parents, (0, 1, 6))
    parent_cloud = _parent_max(finishes, parents, (2,))
    parent_vcpu = _parent_max(finishes, parents, (5,))
    if action == 0:
        end = max(float(frees[0]), full) + t_local
        finishes[step, 0] = end
        frees[0] = end
        chosen = end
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
        chosen = vdl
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
        chosen = download
    return finishes, frees, chosen


def hard_makespan(obs, actions):
    """Makespan of each graph. `actions` are in rank order."""
    obs = np.asarray(obs, dtype=np.float64)
    actions = np.asarray(actions, dtype=np.int32)
    single = obs.ndim == 2
    if single:
        obs = obs[None, ...]
        actions = actions[None, ...]
    spans = np.zeros(obs.shape[0], dtype=np.float64)
    for b in range(obs.shape[0]):
        finishes = np.zeros((obs.shape[1], 7), dtype=np.float64)
        frees = np.zeros(7, dtype=np.float64)
        chosen = np.zeros(obs.shape[1], dtype=np.float64)
        for step in range(obs.shape[1]):
            finishes, frees, chosen[step] = branch_update(
                finishes, frees, obs[b], step, actions[b, step])
        spans[b] = float(np.max(chosen))
    if single:
        return float(spans[0])
    return spans


def matches_apply_decision(obs, actions):
    """Maximum absolute gap versus `apply_decision` on the chosen finish."""
    obs = np.asarray(obs, dtype=np.float64)
    actions = np.asarray(actions, dtype=np.int32)
    if obs.ndim == 2:
        obs = obs[None, ...]
        actions = actions[None, ...]
    gap = 0.0
    for b in range(obs.shape[0]):
        fin_a = np.zeros((obs.shape[1], 7), dtype=np.float64)
        fre_a = np.zeros(7, dtype=np.float64)
        fin_b = np.zeros_like(fin_a)
        fre_b = np.zeros_like(fre_a)
        for step in range(obs.shape[1]):
            fin_a, fre_a, chosen = branch_update(fin_a, fre_a, obs[b], step, actions[b, step])
            fin_b, fre_b = apply_decision(fin_b, fre_b, obs[b], step, actions[b, step])
            gap = max(gap, abs(chosen - _chosen(fin_b, step, actions[b, step])))
            gap = max(gap, float(np.max(np.abs(fin_a - fin_b))))
            gap = max(gap, float(np.max(np.abs(fre_a - fre_b))))
    return gap


def _chosen(finishes, step, action):
    action = int(action)
    col = 0 if action == 0 else (6 if action == 2 else 3)
    return float(finishes[step, col])


def _softmax(logits, tau):
    z = np.asarray(logits, dtype=np.float64) / float(tau)
    z = z - np.max(z, axis=-1, keepdims=True)
    p = np.exp(z)
    p /= np.sum(p, axis=-1, keepdims=True)
    return p


def _smooth_max(values, tau):
    values = np.asarray(values, dtype=np.float64)
    flat = values.reshape(-1)
    if flat.size == 0:
        return 0.0
    peak = np.max(flat)
    return float(peak + tau * np.log(np.sum(np.exp((flat - peak) / tau))))


def _masked_smooth_max(finishes, parents, columns, tau):
    if not parents:
        return 0.0
    vals = [float(finishes[source, col]) for source in parents for col in columns]
    return _smooth_max(vals, tau)


def soft_makespan(obs, logits, gate_tau, max_tau):
    """Fully soft makespan. The training forward is hard; this is the slope."""
    obs = np.asarray(obs, dtype=np.float64)
    logits = np.asarray(logits, dtype=np.float64)
    finishes = np.zeros((obs.shape[0], 7), dtype=np.float64)
    frees = np.zeros(7, dtype=np.float64)
    chosen = []
    gate = _softmax(logits, gate_tau)
    for step in range(obs.shape[0]):
        ends = []
        branches_f = []
        branches_r = []
        for action in (0, 1, 2):
            fin, fre, end = _soft_branch(finishes, frees, obs, step, action, max_tau)
            ends.append(end)
            branches_f.append(fin)
            branches_r.append(fre)
        ends = np.asarray(ends, dtype=np.float64)
        chosen.append(float(np.dot(gate[step], ends)))
        finishes = sum(gate[step, k] * branches_f[k] for k in range(3))
        frees = sum(gate[step, k] * branches_r[k] for k in range(3))
    return _smooth_max(chosen, max_tau)


def _soft_branch(finishes, frees, obs, step, action, tau):
    finishes = np.array(finishes, dtype=np.float64, copy=True)
    frees = np.array(frees, dtype=np.float64, copy=True)
    end = _soft_completion(finishes, frees, obs, step, action, tau)
    action = int(action)
    if action == 0:
        finishes[step, 0] = end
        frees[0] = end
    elif action == 2:
        # Completion is the download. Intermediate clocks use the same smooth max.
        parents = _parents(obs, step)
        row = obs[step]
        t_vul, t_vcpu, t_vdl = float(row[5]), float(row[6]), float(row[7])
        full = _masked_smooth_max(finishes, parents, (0, 3, 6), tau)
        parent_vcpu = _masked_smooth_max(finishes, parents, (5,), tau)
        vul = _smooth_max([float(frees[4]), full], tau) + t_vul
        vcpu = _smooth_max([float(frees[5]), vul, parent_vcpu], tau) + t_vcpu
        finishes[step, 4] = vul
        finishes[step, 5] = vcpu
        finishes[step, 6] = end
        frees[4] = vul
        frees[5] = vcpu
        frees[6] = end
    else:
        parents = _parents(obs, step)
        row = obs[step]
        t_ul, t_cpu, t_dl = float(row[2]), float(row[3]), float(row[4])
        mec_data = _masked_smooth_max(finishes, parents, (0, 1, 6), tau)
        parent_cloud = _masked_smooth_max(finishes, parents, (2,), tau)
        upload = _smooth_max([float(frees[1]), mec_data], tau) + t_ul
        cpu = _smooth_max([float(frees[2]), upload, parent_cloud], tau) + t_cpu
        finishes[step, 1] = upload
        finishes[step, 2] = cpu
        finishes[step, 3] = end
        frees[1] = upload
        frees[2] = cpu
        frees[3] = end
    return finishes, frees, end


def _soft_completion(finishes, frees, obs, step, action, tau):
    parents = _parents(obs, step)
    row = obs[step]
    t_local, t_ul, t_cpu, t_dl, t_vul, t_vcpu, t_vdl = [float(v) for v in row[1:8]]
    full = _masked_smooth_max(finishes, parents, (0, 3, 6), tau)
    mec_data = _masked_smooth_max(finishes, parents, (0, 1, 6), tau)
    parent_cloud = _masked_smooth_max(finishes, parents, (2,), tau)
    parent_vcpu = _masked_smooth_max(finishes, parents, (5,), tau)
    action = int(action)
    if action == 0:
        return _smooth_max([float(frees[0]), full], tau) + t_local
    if action == 2:
        vul = _smooth_max([float(frees[4]), full], tau) + t_vul
        vcpu = _smooth_max([float(frees[5]), vul, parent_vcpu], tau) + t_vcpu
        return _smooth_max([float(frees[6]), vcpu], tau) + t_vdl
    upload = _smooth_max([float(frees[1]), mec_data], tau) + t_ul
    cpu = _smooth_max([float(frees[2]), upload, parent_cloud], tau) + t_cpu
    return _smooth_max([float(frees[3]), cpu], tau) + t_dl
