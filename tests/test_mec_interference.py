"""Item 2: one Poisson interferer count per graph, MEC link only."""
import math
import os
import sys
import types
import importlib.util

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)

from env.mec_offloaing_envs.channel import (
    IDLE_MEC_MBPS,
    IDLE_V2V_MBPS,
    INTERFERER_MEAN,
    P_V2I_W,
    airtime_s,
    draw_n_other,
    mec_mbps,
    sinr,
)
from env.mec_offloaing_envs.offloading_task_graph import OffloadingTaskGraph

GRAPH = os.path.join(
    ROOT,
    "env/mec_offloaing_envs/data/meta_offloading_20/offload_random20_4/random.20.",
)


def check(name, cond):
    if not cond:
        raise AssertionError(name)
    print("ok", name)


def close(name, got, want, tol=1e-9):
    if abs(got - want) > tol:
        raise AssertionError("%s got %.12g want %.12g" % (name, got, want))
    print("ok", name, "%.6f" % got)


def closed_form_mbps(n_other):
    sinr0 = 40.0
    sinr_n = sinr0 / (1.0 + n_other * sinr0)
    return 10.0 * math.log2(1.0 + sinr_n)


def test_formula():
    check("mean is 3", INTERFERER_MEAN == 3.0)
    for n in (0, 1, 2, 3, 7):
        close("sinr identity %d" % n, sinr(P_V2I_W, n), 40.0 / (1.0 + n * 40.0))
        close("mec mbps %d" % n, mec_mbps(n), closed_form_mbps(n))
    close("idle matches N=0", mec_mbps(0), IDLE_MEC_MBPS, tol=0.0)
    close("v2v stays idle", IDLE_V2V_MBPS, 10.0 * math.log2(11.0))
    # Published operating points, within 0.01 Mbps of the rounded figures.
    close("N1 ~ 9.82", mec_mbps(1), 9.82, tol=1e-2)
    close("N2 ~ 5.79", mec_mbps(2), 5.79, tol=1e-2)
    close("N3 ~ 4.12", mec_mbps(3), 4.12, tol=1e-2)


def test_poisson():
    rng = np.random.RandomState(0)
    draws = np.asarray([draw_n_other(rng) for _ in range(20000)], dtype=np.int64)
    check("nonnegative integers", draws.min() >= 0)
    close("sample mean", float(draws.mean()), 3.0, tol=0.05)
    check("not a constant", len(set(draws.tolist())) > 1)
    a = [draw_n_other(np.random.RandomState(1)) for _ in range(8)]
    check("same seed same draw", len(set(a)) == 1)


def _load_env():
    gym = types.ModuleType("gym")
    gym_core = types.ModuleType("gym.core")

    class Env(object):
        pass

    gym_core.Env = Env
    gym.core = gym_core
    sys.modules["gym"] = gym
    sys.modules["gym.core"] = gym_core
    tf = types.ModuleType("tensorflow")
    tf.compat = types.SimpleNamespace(v1=types.SimpleNamespace())
    sys.modules["tensorflow"] = tf
    pkg = types.ModuleType("samplers")
    pkg.__path__ = [os.path.join(ROOT, "samplers")]
    pkg.__package__ = "samplers"
    sys.modules["samplers"] = pkg
    spec = importlib.util.spec_from_file_location(
        "samplers.vectorized_env_executor",
        os.path.join(ROOT, "samplers/vectorized_env_executor.py"),
    )
    mod = importlib.util.module_from_spec(spec)
    sys.modules["samplers.vectorized_env_executor"] = mod
    spec.loader.exec_module(mod)
    from env.mec_offloaing_envs.offloading_env import OffloadingEnvironment, Resources
    return OffloadingEnvironment, Resources


def _row(encode, task_id):
    for row in encode:
        if int(round(float(row[0]))) == task_id:
            return row
    raise AssertionError("missing task %s" % task_id)


def _prepare(env, n_other):
    graph = OffloadingTaskGraph(GRAPH + "0.gv")
    env._bind_mec_interferers(graph, n_other)
    graph.prioritize_tasks(env.resource_cluster)
    encode = np.array(
        graph.encode_point_sequence_with_ranking_and_cost(
            graph.prioritize_sequence, env.resource_cluster
        ),
        dtype=np.float32,
    )
    return graph, encode


def test_obs_and_scheduler():
    OffloadingEnvironment, Resources = _load_env()
    env = OffloadingEnvironment.__new__(OffloadingEnvironment)
    env.resource_cluster = Resources(
        mec_process_capable=(5.0 * 1024 * 1024),
        mobile_process_capable=(1.0 * 1024 * 1024),
    )
    env._interferer_rng = np.random.RandomState(0)

    quiet, quiet_enc = _prepare(env, 0)
    busy, busy_enc = _prepare(env, 2)
    check("obs width stays 48", quiet_enc.shape[1] == 48 and busy_enc.shape[1] == 48)
    check("twenty rows", quiet_enc.shape[0] == 20 and busy_enc.shape[0] == 20)

    for task_id, task in enumerate(quiet.task_list):
        q = _row(quiet_enc, task_id)
        b = _row(busy_enc, task_id)
        close(
            "N0 uplink %d" % task_id,
            float(q[2]),
            airtime_s(task.processing_data_size, IDLE_MEC_MBPS),
            tol=1e-3,
        )
        close(
            "N2 uplink %d" % task_id,
            float(b[2]),
            airtime_s(task.processing_data_size, mec_mbps(2)),
            tol=1e-3,
        )
        close(
            "N2 downlink %d" % task_id,
            float(b[4]),
            airtime_s(task.transmission_data_size, mec_mbps(2)),
            tol=1e-3,
        )
        close("v2v uplink unchanged %d" % task_id, float(q[5]), float(b[5]), tol=1e-4)
        close(
            "v2v is idle rate %d" % task_id,
            float(b[5]),
            airtime_s(task.processing_data_size, IDLE_V2V_MBPS),
            tol=1e-3,
        )
        close("local cpu unchanged %d" % task_id, float(q[1]), float(b[1]), tol=1e-4)
        close("mec cpu unchanged %d" % task_id, float(q[3]), float(b[3]), tol=1e-4)
        check("uplink is not the integer N", abs(float(b[2]) - 2.0) > 1.0)
    check("N2 slower than N0", float(_row(busy_enc, 0)[2]) > float(_row(quiet_enc, 0)[2]))

    def isolated_mec(graph):
        saved = graph.pre_task_sets[0]
        graph.pre_task_sets[0] = set()
        _, makespan, _, _ = env.get_scheduling_cost_step_by_step([(0, 1)], graph)
        graph.pre_task_sets[0] = saved
        task = graph.task_list[0]
        return makespan, (
            airtime_s(task.processing_data_size, graph.mec_mbps)
            + task.processing_data_size / (5.0 * 1024 * 1024)
            + airtime_s(task.transmission_data_size, graph.mec_mbps)
        )

    # Schedule the busy graph first so a leaked rate would speed the quiet graph up.
    got_busy, want_busy = isolated_mec(busy)
    got_quiet, want_quiet = isolated_mec(quiet)
    got_busy_again, _ = isolated_mec(busy)
    close("busy makespan", got_busy, want_busy, tol=1e-4)
    close("quiet makespan after busy", got_quiet, want_quiet, tol=1e-4)
    close("busy stable", got_busy_again, want_busy, tol=1e-4)
    check("two graphs do not share a rate", abs(got_busy - got_quiet) > 1.0)

    saved = busy.pre_task_sets[0]
    busy.pre_task_sets[0] = set()
    _, v2v_span, _, _ = env.get_scheduling_cost_step_by_step([(0, 2)], busy)
    busy.pre_task_sets[0] = saved
    task = busy.task_list[0]
    want_v2v = (
        airtime_s(task.processing_data_size, IDLE_V2V_MBPS)
        + task.processing_data_size / (1.0 * 1024 * 1024)
        + airtime_s(task.transmission_data_size, IDLE_V2V_MBPS)
    )
    close("v2v hop ignores N", v2v_span, want_v2v, tol=1e-4)
    close("cluster v2v restored", env.resource_cluster.bandwidth_v2v, IDLE_V2V_MBPS, tol=0.0)
    close("cluster mec follows last graph", env.resource_cluster.bandwidth_up, busy.mec_mbps, tol=0.0)
    close("up and down match", env.resource_cluster.bandwidth_dl, busy.mec_mbps, tol=0.0)


def test_loader_draws_once():
    OffloadingEnvironment, Resources = _load_env()
    env = OffloadingEnvironment.__new__(OffloadingEnvironment)
    env.resource_cluster = Resources(
        mec_process_capable=(5.0 * 1024 * 1024),
        mobile_process_capable=(1.0 * 1024 * 1024),
    )
    env._interferer_rng = np.random.RandomState(7)
    encoder_batchs, _, task_graph_batchs, _, _, _ = env.generate_point_batch_for_random_graphs(
        4, 4, GRAPH, False
    )
    encode = encoder_batchs[0]
    graphs = task_graph_batchs[0]
    check("batch obs rank", encode.shape == (4, 20, 48))
    seen = []
    for graph, rows in zip(graphs, encode):
        seen.append(graph.n_mec)
        close("stored rate", graph.mec_mbps, mec_mbps(graph.n_mec), tol=0.0)
        implied = []
        for row in rows:
            task = graph.task_list[int(round(float(row[0])))]
            close(
                "row uplink",
                float(row[2]),
                airtime_s(task.processing_data_size, graph.mec_mbps),
                tol=1e-3,
            )
            close(
                "row v2v",
                float(row[5]),
                airtime_s(task.processing_data_size, IDLE_V2V_MBPS),
                tol=1e-3,
            )
            implied.append(task.processing_data_size / float(row[2]))
        span = (max(implied) - min(implied)) / min(implied)
        check("one N inside the graph", span < 1e-4)
        frozen = graph.n_mec
        env.get_scheduling_cost_step_by_step([(0, 1)], graph)
        check("scheduling does not redraw N", graph.n_mec == frozen)
    check("loader used the rng", len(seen) == 4)


if __name__ == "__main__":
    test_formula()
    test_poisson()
    test_obs_and_scheduler()
    test_loader_draws_once()
    print("all item-2 checks passed")
