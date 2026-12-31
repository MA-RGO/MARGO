"""Scenarios for the fixed 100 m link and per-graph MEC interferers."""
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
    airtime_s,
    channel_gain,
    mec_mbps,
)
from env.mec_offloaing_envs.deadlines import ALPHA, KAPPA, stamp
from env.mec_offloaing_envs.offloading_task_graph import OffloadingTaskGraph

GRAPH = os.path.join(
    ROOT,
    "env/mec_offloaing_envs/data/meta_offloading_20/offload_random20_4/random.20.",
)
CPU = 1024.0 * 1024.0


def check(name, cond):
    if not cond:
        raise AssertionError(name)
    print("ok", name)


def close(name, got, want, tol=1e-4):
    if abs(float(got) - float(want)) > tol:
        raise AssertionError("%s got %.8g want %.8g" % (name, got, want))
    print("ok", name)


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


def _env():
    OffloadingEnvironment, Resources = _load_env()
    env = OffloadingEnvironment.__new__(OffloadingEnvironment)
    env.resource_cluster = Resources(
        mec_process_capable=(5.0 * CPU),
        mobile_process_capable=(1.0 * CPU),
    )
    return env


def _load(i=0):
    return OffloadingTaskGraph(GRAPH + str(i) + ".gv")


def _row(encode, task_id):
    for row in encode:
        if int(round(float(row[0]))) == task_id:
            return row
    raise AssertionError(task_id)


def _encode(env, graph):
    graph.prioritize_tasks(env.resource_cluster)
    return np.array(
        graph.encode_point_sequence_with_ranking_and_cost(
            graph.prioritize_sequence, env.resource_cluster
        ),
        dtype=np.float32,
    )


def test_distance_and_rates():
    check("both links use 100 m", channel_gain() == 1e-8 and channel_gain(100) == 1e-8)
    rates = [mec_mbps(n) for n in (0, 1, 2, 3, 7, 100)]
    check("large N stays finite", all(np.isfinite(rates)) and min(rates) > 0.0)
    check("more interferers, slower MEC", rates == sorted(rates, reverse=True))
    close("N0 is the idle MEC rate", rates[0], IDLE_MEC_MBPS, tol=0.0)
    # 80 MiB through the scheduler conversion, both directions, one rate.
    env = _env()
    nbytes = 80 * CPU
    close("byte conversion", env.resource_cluster.up_transmission_cost(nbytes), 80.0 * 8.0 / IDLE_MEC_MBPS, tol=0.0)
    close(
        "downlink conversion matches uplink",
        env.resource_cluster.dl_transmission_cost(nbytes),
        env.resource_cluster.up_transmission_cost(nbytes),
        tol=0.0,
    )


def test_observation_layout_and_structure():
    env = _env()
    base = _load(0)
    env._bind_mec_interferers(base, 0)
    enc0 = _encode(env, base)
    other = _load(0)
    env._bind_mec_interferers(other, 5)
    enc5 = _encode(env, other)
    check("width", enc0.shape == (20, 48) and enc5.shape == (20, 48))
    for task_id, task in enumerate(base.task_list):
        a = _row(enc0, task_id)
        b = _row(enc5, task_id)
        close("local", b[1], task.processing_data_size / CPU, tol=1e-3)
        close("mec cpu is 1/5 local", b[3], float(b[1]) / 5.0, tol=1e-3)
        close("v2v cpu equals local", b[6], b[1], tol=1e-3)
        close("mec uplink N5", b[2], airtime_s(task.processing_data_size, mec_mbps(5)), tol=1e-2)
        close("mec downlink N5", b[4], airtime_s(task.transmission_data_size, mec_mbps(5)), tol=1e-2)
        close("v2v uplink", b[5], airtime_s(task.processing_data_size, IDLE_V2V_MBPS), tol=1e-2)
        close("v2v downlink", b[7], airtime_s(task.transmission_data_size, IDLE_V2V_MBPS), tol=1e-2)
        if task.transmission_data_size > 0:
            close(
                "same MEC rate on both directions",
                float(b[2]) / task.processing_data_size,
                float(b[4]) / task.transmission_data_size,
                tol=1e-6,
            )
        check("predecessor ids ignore N", list(a[8:14]) == list(b[8:14]))
        check("successor ids ignore N", list(a[14:20]) == list(b[14:20]))
    constant = [j for j in range(48) if len(set(np.round(enc5[:, j], 5))) == 1]
    leaked = [j for j in constant if abs(float(enc5[0, j]) - 5.0) < 1e-4]
    check("raw N is not an observation column", leaked == [])


def test_actions_clean():
    env = _env()

    def once(n_other, action):
        graph = _load(0)
        env._bind_mec_interferers(graph, n_other)
        saved = [set(p) for p in graph.pre_task_sets]
        graph.pre_task_sets[0] = set()
        _, span, energy, _ = env.get_scheduling_cost_step_by_step([(0, action)], graph)
        graph.pre_task_sets[0] = saved[0]
        return span, energy[0]

    close("local hop ignores N", once(0, 0)[0], once(9, 0)[0])
    close("v2v hop ignores N", once(0, 2)[0], once(9, 2)[0])
    local_span, local_joule = once(0, 0)
    check("local joules are not the byte-clock seconds", abs(local_joule - local_span) > 1.0)
    close("local joules ignore N", local_joule, once(9, 0)[1])
    mec_fast, _ = once(0, 1)
    mec_slow, _ = once(6, 1)
    check("MEC hop grows with N", mec_slow > mec_fast + 1.0)

    graph = _load(0)
    env._bind_mec_interferers(graph, 4)
    src = next(i for i in range(graph.task_number) if graph.succ_task_sets[i])
    dst = next(iter(graph.succ_task_sets[src]))
    saved = [set(p) for p in graph.pre_task_sets]
    graph.pre_task_sets[src] = set()
    graph.pre_task_sets[dst] = {src}
    _, span, _, ready = env.get_scheduling_cost_step_by_step([(src, 1), (dst, 1)], graph)
    for i, preds in enumerate(saved):
        graph.pre_task_sets[i] = preds

    def hop(task, mbps):
        return (
            airtime_s(task.processing_data_size, mbps)
            + task.processing_data_size / (5.0 * CPU)
            + airtime_s(task.transmission_data_size, mbps)
        )

    r = mec_mbps(4)
    src_task = graph.task_list[src]
    dst_task = graph.task_list[dst]
    src_done = hop(src_task, r)
    # Child upload starts when the parent's upload ends, then its CPU waits
    # for the parent's CPU. Both downloads share one clock.
    src_ul = airtime_s(src_task.processing_data_size, r)
    src_cpu_done = src_ul + src_task.processing_data_size / (5.0 * CPU)
    dst_ul_done = src_ul + airtime_s(dst_task.processing_data_size, r)
    dst_cpu_done = max(src_cpu_done, dst_ul_done) + dst_task.processing_data_size / (5.0 * CPU)
    dst_done = max(src_done, dst_cpu_done) + airtime_s(dst_task.transmission_data_size, r)
    close("chain source uses N", ready[0], src_done)
    close("chain child uses N", ready[1], dst_done)
    close("chain makespan", span, max(src_done, dst_done))
    idle = mec_mbps(0)
    idle_span = max(hop(src_task, idle), hop(dst_task, idle))
    check("chain is not priced at the idle rate", abs(span - idle_span) > 1.0)


def test_batch_reward_and_scale():
    env = _env()
    graphs = []
    scales = []
    for n_other in (0, 6):
        graph = _load(0)
        env._bind_mec_interferers(graph, n_other)
        graph.prioritize_tasks(env.resource_cluster)
        mx, mn = env.calculate_max_min_runningcost(graph.max_data_size, graph.min_data_size)
        up = env.resource_cluster.up_transmission_cost(graph.max_data_size)
        close("scale uses this graph", up, airtime_s(graph.max_data_size, graph.mec_mbps))
        close(
            "stored hop bound",
            mx,
            max(
                up,
                env.resource_cluster.dl_transmission_cost(graph.max_data_size),
                env.resource_cluster.locally_execution_cost(graph.max_data_size),
            ),
            tol=0.0,
        )
        graphs.append(graph)
        scales.append((mx, mn))
        env._set_energy_bounds(graph, graph.prioritize_sequence)
    check("busy graph has a wider time scale", scales[1][0] > scales[0][0])
    plans = [[(i, 1) for i in g.prioritize_sequence] for g in graphs]
    _, finishes = env.get_reward_batch_step_by_step(
        plans, graphs, [s[0] for s in scales], [s[1] for s in scales]
    )
    check("batch keeps each graph's MEC rate", finishes[1] > finishes[0] + 1.0)
    # Scheduling the busy graph must not leave the quiet graph on the busy rate.
    _, quiet_again, _, _ = env.get_scheduling_cost_step_by_step(plans[0], graphs[0])
    close("quiet graph after the batch", quiet_again, finishes[0])


def test_deadlines_see_the_same_n():
    check("deadline constants untouched", KAPPA == 1.25 and ALPHA == 0.5)
    env = _env()
    quiet = _load(1)
    busy = _load(1)
    env._bind_mec_interferers(quiet, 0)
    stamp(quiet, env.resource_cluster)
    env._bind_mec_interferers(busy, 30)
    stamp(busy, env.resource_cluster)
    check("deadline uses the graph rate", busy.D_G > quiet.D_G)
    check("gv file is not where N lives", not hasattr(quiet, "n_mec") or quiet.n_mec == 0)


def test_greedy_and_loader():
    env = _env()
    graph = _load(2)
    env._bind_mec_interferers(graph, 100)
    graph.prioritize_tasks(env.resource_cluster)
    env.task_graphs_batchs = [[graph]]
    plans, times = env.greedy_solution()
    _, span, _, _ = env.get_scheduling_cost_step_by_step(plans[0][0], graph)
    close("greedy finish matches the scheduler", times[0][0], span)
    close("greedy kept the crowded MEC rate", env.resource_cluster.bandwidth_up, mec_mbps(100))
    close("greedy kept V2V idle", env.resource_cluster.bandwidth_v2v, IDLE_V2V_MBPS, tol=0.0)
    quiet = _load(2)
    env._bind_mec_interferers(quiet, 0)
    quiet.prioritize_tasks(env.resource_cluster)
    env.task_graphs_batchs = [[quiet]]
    _, quiet_times = env.greedy_solution()
    check("greedy on a crowded MEC is slower than on an idle MEC", times[0][0] > quiet_times[0][0] + 1.0)

    def load(seed):
        runner = _env()
        runner._interferer_rng = np.random.RandomState(seed)
        _, _, batches, _, _, _ = runner.generate_point_batch_for_random_graphs(4, 4, GRAPH, False)
        return [g.n_mec for g in batches[0]], batches[0], runner

    n_a, graphs_a, runner_a = load(4)
    n_b, _, _ = load(4)
    n_c, _, _ = load(5)
    check("same seed, same interferers", n_a == n_b)
    check("different seed can differ", n_a != n_c)
    # Observations were built at load. The cluster now sits on the last graph.
    last = graphs_a[-1]
    close("cluster rests on the last graph", runner_a.resource_cluster.bandwidth_up, last.mec_mbps, tol=0.0)
    for graph in graphs_a:
        runner_a._use_graph_channel(graph)
        close("replayed rate", runner_a.resource_cluster.bandwidth_up, mec_mbps(graph.n_mec), tol=0.0)
        close("replayed V2V", runner_a.resource_cluster.bandwidth_v2v, IDLE_V2V_MBPS, tol=0.0)

    runner = _env()
    runner._interferer_rng = np.random.RandomState(4)
    batches, _, _, _, _, _ = runner.generate_point_batch_for_random_graphs(4, 4, GRAPH, True)
    check("time-major keeps the feature width", batches[0].shape[-1] == 48)


if __name__ == "__main__":
    test_distance_and_rates()
    test_observation_layout_and_structure()
    test_actions_clean()
    test_batch_reward_and_scale()
    test_deadlines_see_the_same_n()
    test_greedy_and_loader()
    print("all scenario checks passed")
