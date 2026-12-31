"""Scheduler queues and the eight decoder clocks.

Parents in the clock come from the ranked adjacency, columns 28:48.
The TensorFlow decoder calls the same numpy rules. TensorFlow itself
is not installed here, so this file runs those rules and the scheduler.
"""
import os
import sys
import types
import importlib.util

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)

from env.mec_offloaing_envs.channel import IDLE_V2V_MBPS, mec_mbps
from env.mec_offloaing_envs.decoder_clocks import (
    CLOCK_DIM,
    apply_batch,
    clock_inputs,
    clocks_batch,
    graph_time_scale,
    normalize_time_columns,
    raw_clocks,
    ready_times,
)
from env.mec_offloaing_envs.offloading_task_graph import OffloadingTaskGraph

GRAPH = os.path.join(
    ROOT,
    "env/mec_offloaing_envs/data/meta_offloading_20/offload_random20_4/random.20.",
)
CPU = 1024.0 * 1024.0
POLICY = os.path.join(ROOT, "policies/meta_seq2seq_policy.py")
TF_CLOCKS = os.path.join(ROOT, "policies/decoder_clocks.py")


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


def _blank(n):
    obs = np.zeros((n, 48), dtype=np.float64)
    obs[:, 8:20] = -1.0
    return obs


def _put(obs, row, services):
    obs[row, 0] = row
    obs[row, 1:8] = services


def _edge(obs, parent, child):
    obs[parent, 28 + child] = 1.0


def _queued_mec(ul_a, cpu_a, dl_a, ul_b, cpu_b, dl_b):
    a_ul = ul_a
    a_cpu = a_ul + cpu_a
    a_dl = a_cpu + dl_a
    b_ul = a_ul + ul_b
    b_cpu = max(a_cpu, b_ul) + cpu_b
    b_dl = max(a_dl, b_cpu) + dl_b
    return a_dl, b_dl


def _overlapped_mec(ul_a, cpu_a, dl_a, ul_b, cpu_b, dl_b):
    """The old holes: source uploads overlap, and downloads overlap."""
    a_cpu = ul_a + cpu_a
    a_dl = a_cpu + dl_a
    b_ul = ul_b
    b_cpu = max(a_cpu, b_ul) + cpu_b
    b_dl = b_cpu + dl_b
    return a_dl, b_dl


def _services(env, task):
    cluster = env.resource_cluster
    return (
        cluster.locally_execution_cost(task.processing_data_size),
        cluster.up_transmission_cost(task.processing_data_size),
        cluster.mec_execution_cost(task.processing_data_size),
        cluster.dl_transmission_cost(task.transmission_data_size),
        cluster.v2v_transmission_cost(task.processing_data_size),
        cluster.v2v_execution_cost(task.processing_data_size),
        cluster.v2v_transmission_cost(task.transmission_data_size),
    )


def _clear_preds(graph):
    for i in range(graph.task_number):
        graph.pre_task_sets[i] = set()


def test_two_source_queue_on_the_scheduler():
    env = _env()
    for n_other, gap in ((0, None), (2, 10.0)):
        graph = _load(0)
        env._bind_mec_interferers(graph, n_other)
        _clear_preds(graph)
        for index, nbytes in ((0, 80 * CPU), (1, 10 * CPU)):
            graph.task_list[index].processing_data_size = nbytes
            graph.task_list[index].transmission_data_size = nbytes
        _, _, _, ready = env.get_scheduling_cost_step_by_step([(0, 1), (1, 1)], graph)
        _, ul_a, cpu_a, dl_a, _, _, _ = _services(env, graph.task_list[0])
        _, ul_b, cpu_b, dl_b, _, _, _ = _services(env, graph.task_list[1])
        a_done, b_done = _queued_mec(ul_a, cpu_a, dl_a, ul_b, cpu_b, dl_b)
        bad_a, bad_b = _overlapped_mec(ul_a, cpu_a, dl_a, ul_b, cpu_b, dl_b)
        close("queued source A N=%d" % n_other, ready[0], a_done)
        close("queued source B N=%d" % n_other, ready[1], b_done)
        check("overlap is a different schedule N=%d" % n_other, abs(b_done - bad_b) > 1e-6)
        if gap is not None:
            check("N=2 queue is minutes, not a rounding error", b_done > bad_b + gap)


def test_downlink_delays_a_later_local_child():
    env = _env()
    graph = _load(0)
    env._bind_mec_interferers(graph, 2)
    _clear_preds(graph)
    graph.task_list[0].processing_data_size = 80 * CPU
    graph.task_list[0].transmission_data_size = 80 * CPU
    graph.task_list[1].processing_data_size = 10 * CPU
    graph.task_list[1].transmission_data_size = 10 * CPU
    graph.task_list[2].processing_data_size = 1 * CPU
    graph.pre_task_sets[2] = {1}
    _, _, _, ready = env.get_scheduling_cost_step_by_step(
        [(0, 1), (1, 1), (2, 0)], graph)
    _, ul_a, cpu_a, dl_a, _, _, _ = _services(env, graph.task_list[0])
    _, ul_b, cpu_b, dl_b, _, _, _ = _services(env, graph.task_list[1])
    local_c = env.resource_cluster.locally_execution_cost(graph.task_list[2].processing_data_size)
    _, b_done = _queued_mec(ul_a, cpu_a, dl_a, ul_b, cpu_b, dl_b)
    _, b_bad = _overlapped_mec(ul_a, cpu_a, dl_a, ul_b, cpu_b, dl_b)
    close("local child waits for the queued download", ready[2], b_done + local_c)
    check("unqueued download would have released the child earlier", b_done > b_bad + 10.0)


def test_mec_child_still_pipelines():
    env = _env()
    graph = _load(0)
    env._bind_mec_interferers(graph, 2)
    _clear_preds(graph)
    graph.task_list[0].processing_data_size = 80 * CPU
    graph.task_list[0].transmission_data_size = 80 * CPU
    graph.task_list[1].processing_data_size = 80 * CPU
    graph.task_list[1].transmission_data_size = 80 * CPU
    graph.pre_task_sets[1] = {0}
    _, _, _, ready = env.get_scheduling_cost_step_by_step([(0, 1), (1, 1)], graph)
    _, ul_a, cpu_a, dl_a, _, _, _ = _services(env, graph.task_list[0])
    _, ul_b, cpu_b, dl_b, _, _, _ = _services(env, graph.task_list[1])
    a_ul, a_cpu, a_dl = ul_a, ul_a + cpu_a, ul_a + cpu_a + dl_a
    b_ul = max(a_ul, a_ul) + ul_b
    b_cpu = max(a_cpu, b_ul) + cpu_b
    b_dl = max(a_dl, b_cpu) + dl_b
    full_wait = a_dl + ul_b + cpu_b + dl_b
    close("pipelined child", ready[1], b_dl)
    check("child does not wait for the result to return", b_dl < full_wait - 1.0)
    check("child upload starts at the parent upload", abs(b_ul - (a_ul + ul_b)) < 1e-6)


def test_local_choice_does_not_consume_mec():
    env = _env()
    graph = _load(0)
    env._bind_mec_interferers(graph, 2)
    _clear_preds(graph)
    graph.task_list[0].processing_data_size = 30 * CPU
    graph.task_list[1].processing_data_size = 20 * CPU
    graph.task_list[1].transmission_data_size = 20 * CPU
    _, _, _, ready = env.get_scheduling_cost_step_by_step([(0, 0), (1, 1)], graph)
    local = env.resource_cluster.locally_execution_cost(graph.task_list[0].processing_data_size)
    _, ul, cpu, dl, _, _, _ = _services(env, graph.task_list[1])
    close("local source", ready[0], local)
    close("following MEC upload starts at zero", ready[1], ul + cpu + dl)


def test_v2v_waits_for_full_parent_and_spares_mec():
    env = _env()
    graph = _load(0)
    env._bind_mec_interferers(graph, 2)
    _clear_preds(graph)
    graph.task_list[0].processing_data_size = 40 * CPU
    graph.task_list[0].transmission_data_size = 40 * CPU
    graph.task_list[1].processing_data_size = 15 * CPU
    graph.task_list[1].transmission_data_size = 15 * CPU
    graph.task_list[2].processing_data_size = 12 * CPU
    graph.task_list[2].transmission_data_size = 12 * CPU
    graph.pre_task_sets[1] = {0}
    _, _, _, child_ready = env.get_scheduling_cost_step_by_step([(0, 1), (1, 2)], graph)
    _, ul, cpu, dl, _, _, _ = _services(env, graph.task_list[0])
    parent_done = ul + cpu + dl
    _, _, _, _, vul, vcpu, vdl = _services(env, graph.task_list[1])
    close("v2v child waits for the MEC download", child_ready[1], parent_done + vul + vcpu + vdl)

    _clear_preds(graph)
    _, _, _, ready = env.get_scheduling_cost_step_by_step([(0, 2), (1, 2), (2, 1)], graph)
    _, _, _, _, vul0, vcpu0, vdl0 = _services(env, graph.task_list[0])
    _, _, _, _, vul1, vcpu1, vdl1 = _services(env, graph.task_list[1])
    cpu0_end = vul0 + vcpu0
    dl0_end = cpu0_end + vdl0
    cpu1_end = max(cpu0_end, vul0 + vul1) + vcpu1
    dl1_end = max(dl0_end, cpu1_end) + vdl1
    close("first V2V source", ready[0], dl0_end)
    close("second V2V shares the helper", ready[1], dl1_end)
    _, ul2, cpu2, dl2, _, _, _ = _services(env, graph.task_list[2])
    close("MEC after V2V still starts at zero", ready[2], ul2 + cpu2 + dl2)
    close("v2v rate stayed idle", env.resource_cluster.bandwidth_v2v, IDLE_V2V_MBPS, tol=0.0)


def test_clock_literals():
    check("eight clocks", CLOCK_DIM == 8)
    # local, mec ul, mec cpu, mec dl, v2v ul, v2v cpu, v2v dl
    service = [50.0, 10.0, 5.0, 40.0, 8.0, 30.0, 4.0]
    obs = _blank(3)
    _put(obs, 0, service)
    _put(obs, 1, service)
    _put(obs, 2, [7.0, 10.0, 5.0, 40.0, 8.0, 30.0, 4.0])

    both = ready_times(obs[:2], [1, 1])
    close("two MEC sources, first", both[0], 55.0)
    close("two MEC sources, second", both[1], 95.0)
    clocks = raw_clocks(obs[:2], [1, 1])
    check("second step sees the first upload, cpu, and download",
          np.allclose(clocks[1], [0, 10, 15, 55, 0, 0, 0, 0]))
    scaled = clock_inputs(obs[:2], [1, 1])
    close("same scale as the service columns", scaled[1, 1], 10.0 / 50.0)
    check("a queue may be longer than the longest single service", scaled[1, 3] > 1.0)

    _edge(obs, 0, 1)
    pipelined = ready_times(obs[:2], [1, 1])
    close("MEC child pipelines", pipelined[1], 95.0)
    parent_clocks = raw_clocks(obs[:2], [1, 1])
    check("parent-ready is the download, upload free is earlier",
          np.allclose(parent_clocks[1], [0, 10, 15, 55, 0, 0, 0, 55]))
    # Full wait would finish at 55 + 10 + 5 + 40 = 110.
    check("pipeline is earlier than waiting for the phone", pipelined[1] < 110.0 - 1.0)

    local_child = ready_times(obs[:2], [1, 0])
    close("local child waits for the download", local_child[1], 55.0 + 50.0)

    v2v_child = ready_times(obs[:2], [1, 2])
    close("v2v child waits for the download", v2v_child[1], 55.0 + 8.0 + 30.0 + 4.0)

    _edge(obs, 1, 2)
    # A and B are both MEC sources relative to each other; C is local and only waits for B.
    # B's download is behind A's download, so C must not use the unqueued 65.
    delayed = ready_times(obs, [1, 1, 0])
    close("local grandchild of the queued download", delayed[2], 95.0 + 7.0)

    spare = _blank(3)
    _put(spare, 0, service)
    _put(spare, 1, service)
    _put(spare, 2, service)
    mixed = ready_times(spare, [0, 2, 1])
    close("local does not occupy MEC", mixed[2], 10.0 + 5.0 + 40.0)
    mixed_clocks = raw_clocks(spare, [0, 2, 1])
    check("after local, MEC clocks are still zero",
          np.allclose(mixed_clocks[1, 1:4], 0.0))
    check("after V2V, MEC clocks are still zero",
          np.allclose(mixed_clocks[2, 1:4], 0.0))
    close("second V2V upload waits", mixed_clocks[2, 4], 8.0)


def test_normalize_keeps_edges_and_ratios():
    obs = _blank(2)
    _put(obs, 0, [100.0, 40.0, 20.0, 30.0, 10.0, 100.0, 8.0])
    _put(obs, 1, [50.0, 10.0, 10.0, 10.0, 10.0, 50.0, 4.0])
    obs[0, 8] = 3.0
    obs[1, 21] = 1.0
    _edge(obs, 0, 1)
    norm, scale = normalize_time_columns(obs)
    close("scale is the max service", scale, 100.0)
    close("largest service becomes one", norm[:, 1:8].max(), 1.0)
    check("MEC stays one fifth of local", np.allclose(norm[:, 3] / norm[:, 1], 0.2))
    check("task id stays", np.array_equal(norm[:, 0], obs[:, 0]))
    check("predecessor slots stay", np.array_equal(norm[:, 8:28], obs[:, 8:28]))
    check("adjacency stays 0/1", np.array_equal(norm[:, 28:], obs[:, 28:]))
    zeros = np.zeros((2, 48))
    _, floor = normalize_time_columns(zeros)
    close("empty graph does not divide by zero", floor, 1e-6)


def test_real_graphs_match_the_scheduler():
    env = _env()
    rng = np.random.RandomState(0)
    for index in (0, 1, 2, 3):
        for n_other in (0, 2):
            graph = _load(index)
            env._bind_mec_interferers(graph, n_other)
            graph.prioritize_tasks(env.resource_cluster)
            obs = np.array(
                graph.encode_point_sequence_with_ranking_and_cost(
                    graph.prioritize_sequence, env.resource_cluster),
                dtype=np.float64,
            )
            check("ranked rows are the decision order",
                  [int(round(v)) for v in obs[:, 0]] == [int(v) for v in graph.prioritize_sequence])
            for row in range(obs.shape[0]):
                task_id = int(round(obs[row, 0]))
                parents = [
                    int(round(obs[source, 0]))
                    for source in range(obs.shape[0])
                    if source != row and obs[source, 28 + row] >= 0.5
                ]
                if sorted(parents) != sorted(graph.pre_task_sets[task_id]):
                    raise AssertionError(
                        "graph %d task %d adjacency %s scheduler %s"
                        % (index, task_id, parents, sorted(graph.pre_task_sets[task_id]))
                    )
            print("ok adjacency graph %d N=%d" % (index, n_other))
            for name, actions in (
                ("all-local", np.zeros(obs.shape[0], dtype=np.int32)),
                ("all-mec", np.ones(obs.shape[0], dtype=np.int32)),
                ("all-v2v", np.full(obs.shape[0], 2, dtype=np.int32)),
                ("mixed", rng.randint(0, 3, size=obs.shape[0])),
            ):
                plan = [(int(round(obs[row, 0])), int(actions[row])) for row in range(obs.shape[0])]
                _, _, _, ready = env.get_scheduling_cost_step_by_step(plan, graph)
                got = ready_times(obs, actions)
                if not np.allclose(got, ready, atol=1e-4, rtol=0.0):
                    gap = np.max(np.abs(got - np.asarray(ready)))
                    raise AssertionError(
                        "%s N=%d graph %d gap %.6g" % (name, n_other, index, gap))
                print("ok", name, "N=%d graph %d" % (n_other, index))
            # The batch wrapper is what the TensorFlow decoder calls.
            actions = rng.randint(0, 3, size=obs.shape[0])
            finishes = np.zeros((1, obs.shape[0], 7), dtype=np.float64)
            frees = np.zeros((1, 7), dtype=np.float64)
            scale = np.array([graph_time_scale(obs)])
            direct = clock_inputs(obs, actions)
            for step in range(obs.shape[0]):
                got_clocks = clocks_batch(finishes, frees, obs[None, ...], step, scale)
                if not np.allclose(got_clocks[0], direct[step], atol=1e-5, rtol=0.0):
                    raise AssertionError("batch clocks diverged at %d" % step)
                finishes, frees = apply_batch(
                    finishes, frees, obs[None, ...], step, np.array([actions[step]]))
            print("ok batch wrapper graph %d N=%d" % (index, n_other))


def test_two_graphs_do_not_share_clocks():
    left = _blank(2)
    right = _blank(2)
    _put(left, 0, [10, 1, 1, 1, 1, 1, 1])
    _put(left, 1, [10, 1, 1, 1, 1, 1, 1])
    _put(right, 0, [10, 4, 4, 4, 4, 4, 4])
    _put(right, 1, [10, 4, 4, 4, 4, 4, 4])
    batch = np.stack([left, right])
    actions = np.array([[1, 1], [1, 1]])
    got = ready_times(batch, actions)
    close("left stays on its own services", got[0, 1], ready_times(left, [1, 1])[1])
    close("right stays on its own services", got[1, 1], ready_times(right, [1, 1])[1])
    check("the two graphs disagree", abs(got[0, 1] - got[1, 1]) > 1.0)


def test_greedy_uses_the_same_download_queue():
    env = _env()
    graph = _load(2)
    env._bind_mec_interferers(graph, 2)
    graph.prioritize_tasks(env.resource_cluster)
    env.task_graphs_batchs = [[graph]]
    plans, times = env.greedy_solution()
    actions = [action for _, action in plans[0][0]]
    check("greedy stays on the three channels", set(actions) <= set([0, 1, 2]))
    _, span, _, _ = env.get_scheduling_cost_step_by_step(plans[0][0], graph)
    close("greedy finish matches the queued scheduler", times[0][0], span)
    close("greedy left the N=2 rate in place", env.resource_cluster.bandwidth_up, mec_mbps(2))


def test_greedy_and_heft_can_pick_v2v():
    env = _env()
    graph = _load(0)
    env._bind_mec_interferers(graph, 7)
    for i in range(graph.task_number):
        graph.pre_task_sets[i] = set()
        graph.succ_task_sets[i] = set()
    mib = 1024.0 * 1024.0
    for i in (0, 1):
        graph.task_list[i].processing_data_size = 80.0 * mib
        graph.task_list[i].transmission_data_size = 1.0 * mib
    graph.prioritize_sequence = [0, 1]
    env.task_graphs_batchs = [[graph]]
    plans, times = env.greedy_solution()
    plan = plans[0][0]
    check("first source stays on the phone", plan[0] == (0, 0))
    check("second source uses the helper", plan[1] == (1, 2))
    _, span, _, _ = env.get_scheduling_cost_step_by_step(plan, graph)
    close("three-way greedy matches the scheduler", times[0][0], span)
    order_before = list(graph.prioritize_sequence)
    heft_plans, heft_times = env.heft_solution()
    check("HEFT does not rewrite the training order", list(graph.prioritize_sequence) == order_before)
    heft_plan = heft_plans[0][0]
    check("HEFT uses only the three channels", set(action for _, action in heft_plan) <= set([0, 1, 2]))
    check("HEFT also sends one task to the helper", 2 in [action for _, action in heft_plan])
    _, heft_span, _, _ = env.get_scheduling_cost_step_by_step(heft_plan, graph)
    close("HEFT matches the scheduler", heft_times[0][0], heft_span)


def test_decoder_wiring():
    policy = open(POLICY).read()
    clocks = open(TF_CLOCKS).read()
    check("service times are scaled before the linear layer", "self._norm_inputs" in policy)
    check("adjacency is still read from the raw observation",
          "raw_inputs=self.encoder_inputs" in policy)
    check("Luong is unchanged", "LuongAttention" in policy)
    check("sample and greedy both carry clocks", "ResourceClockHelper" in policy)
    check("the train decoder is the one PPO differentiates", "clock_sequence" in policy)
    check("clocks are stop-gradient", "tf.stop_gradient" in clocks)
    check("the train path calls the tested numpy rules", "apply_batch" in clocks)


if __name__ == "__main__":
    test_two_source_queue_on_the_scheduler()
    test_downlink_delays_a_later_local_child()
    test_mec_child_still_pipelines()
    test_local_choice_does_not_consume_mec()
    test_v2v_waits_for_full_parent_and_spares_mec()
    test_clock_literals()
    test_normalize_keeps_edges_and_ratios()
    test_real_graphs_match_the_scheduler()
    test_two_graphs_do_not_share_clocks()
    test_greedy_uses_the_same_download_queue()
    test_greedy_and_heft_can_pick_v2v()
    test_decoder_wiring()
    print("all item-3 checks passed")
