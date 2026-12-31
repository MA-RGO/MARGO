"""Deadline fields stamped on the parsed graph. The .gv file is not rewritten.

d_i = EFT_i + alpha * (LFT_i - EFT_i)
D_G = kappa * max EFT

EFT/LFT ignore the queue. Service time is the best of local, MEC, and V2V.
"""

KAPPA = 1.25
ALPHA = 0.5
DEADLINE_TYPE = "soft"
CLASS_WEIGHTS = {"high": 2.0, "medium": 1.0, "low": 0.5}
BETA = 1.0


def _service(task, cluster):
    local = task.processing_data_size / cluster.mobile_process_capable
    mec = (
        cluster.up_transmission_cost(task.processing_data_size)
        + task.processing_data_size / cluster.mec_process_capble
        + cluster.dl_transmission_cost(task.transmission_data_size)
    )
    v2v = (
        cluster.v2v_transmission_cost(task.processing_data_size)
        + task.processing_data_size / cluster.v2v_process_capable
        + cluster.v2v_transmission_cost(task.transmission_data_size)
    )
    return min(local, mec, v2v)


def _depths(graph):
    depth = {}

    def walk(i):
        if i in depth:
            return depth[i]
        preds = list(graph.pre_task_sets[i])
        depth[i] = 0 if not preds else 1 + max(walk(p) for p in preds)
        return depth[i]

    for i in range(graph.task_number):
        walk(i)
    return depth


def _criticality(depths, sinks):
    values = sorted(depths.values())
    hi = values[int(0.75 * (len(values) - 1))]
    lo = values[int(0.25 * (len(values) - 1))]
    out = {}
    for tid, depth in depths.items():
        if tid in sinks or depth >= hi:
            out[tid] = "high"
        elif depth >= lo:
            out[tid] = "medium"
        else:
            out[tid] = "low"
    return out


def stamp(graph, cluster, kappa=KAPPA, alpha=ALPHA, deadline_type=DEADLINE_TYPE):
    n = graph.task_number
    dur = [_service(graph.task_list[i], cluster) for i in range(n)]
    depths = _depths(graph)
    eft = [None] * n

    def finish(i):
        if eft[i] is not None:
            return eft[i]
        preds = list(graph.pre_task_sets[i])
        ready = 0.0 if not preds else max(finish(p) for p in preds)
        eft[i] = ready + dur[i]
        return eft[i]

    for i in range(n):
        finish(i)

    graph_lb = max(eft) if eft else 0.0
    d_g = float(kappa) * graph_lb
    sinks = {i for i in range(n) if len(graph.succ_task_sets[i]) == 0}
    lft = [None] * n

    def latest(i):
        if lft[i] is not None:
            return lft[i]
        succs = list(graph.succ_task_sets[i])
        if not succs:
            lft[i] = d_g
        else:
            lft[i] = min(d_g, min(latest(s) - dur[s] for s in succs))
        return lft[i]

    for i in range(n):
        latest(i)

    classes = _criticality(depths, sinks)
    for i in range(n):
        span = max(0.0, lft[i] - eft[i])
        deadline = eft[i] + float(alpha) * span
        if deadline <= 0.0:
            deadline = max(eft[i], 1e-6)
        task = graph.task_list[i]
        task.deadline_s = float(deadline)
        task.deadline_type = deadline_type
        task.criticality_class = classes[i]
        task.tardiness_weight = float(CLASS_WEIGHTS[classes[i]])

    graph.D_G = float(d_g)
    graph.kappa = float(kappa)
    graph.alpha = float(alpha)
    graph.deadline_type = deadline_type


def deadline_penalty(task, ready_s):
    deadline_s = getattr(task, "deadline_s", None)
    if deadline_s is None or float(deadline_s) <= 0.0:
        return 0.0
    late = max(0.0, float(ready_s) - float(deadline_s))
    kind = str(getattr(task, "deadline_type", "soft") or "soft")
    weight = float(getattr(task, "tardiness_weight", 1.0))
    if kind == "soft":
        return BETA * weight * late / float(deadline_s)
    if kind in ("firm", "hard"):
        return BETA * (1.0 if late > 1e-12 else 0.0)
    return 0.0
