"""Joule model for local, MEC radio, and V2V. Latency stays on the byte clock."""
import os
import sys
import types
import importlib.util

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)

from env.mec_offloaing_envs.channel import P_V2I_W, P_V2V_W, airtime_s, mec_mbps
from env.mec_offloaing_envs.energy import (
    CYCLES_PER_BIT,
    F_UE_HZ,
    K,
    MU,
    cycles,
    local_joules,
    mec_joules,
    v2v_joules,
)
from env.mec_offloaing_envs.offloading_task_graph import OffloadingTaskGraph

GRAPH = os.path.join(
    ROOT,
    "env/mec_offloaing_envs/data/meta_offloading_20/offload_random20_4/random.20.",
)
CPU = 1024.0 * 1024.0
TRAINER = os.path.join(ROOT, "meta_trainer.py")
# Fixed size for the arithmetic. The dataset median is measured separately.
EXAMPLE_IN = 67555840.0
EXAMPLE_OUT = 27984896.0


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


def test_formula_on_the_contract_example():
    check("mu is 1", MU == 1.0)
    check("cycles per bit", CYCLES_PER_BIT == 3055.0)
    check("phone frequency", F_UE_HZ == 1e9)
    check("capacitance", K == 1e-28)
    bits = EXAMPLE_IN * 8.0
    close("input is 540.447 Mbit", bits / 1e6, 540.44672, tol=1e-4)
    work = 3055.0 * bits
    close("cycle count", cycles(EXAMPLE_IN), work, tol=0.0)
    expect = 1e-28 * work * (1e9 ** 2)
    close("local joules", local_joules(EXAMPLE_IN), expect, tol=1e-6)
    close("165.1 J on this byte count", local_joules(EXAMPLE_IN), 165.10647376, tol=1e-4)
    cycle_s = work / 1e9
    close("cycle time is 1651 s", cycle_s, 1651.0647376, tol=1e-3)
    close("joules equal 0.1 W times the cycle time", local_joules(EXAMPLE_IN), 0.1 * cycle_s, tol=1e-4)
    byte_s = EXAMPLE_IN / CPU
    check("joules are not 0.1 W times the byte clock", abs(local_joules(EXAMPLE_IN) - 0.1 * byte_s) > 100.0)
    server = 1e-28 * work * ((5.0 * 1e9) ** 2)
    close("a 5 GHz server CPU would be 25x local", server, 25.0 * expect, tol=1e-2)

    t_ul = airtime_s(EXAMPLE_IN, mec_mbps(0))
    t_dl = airtime_s(EXAMPLE_OUT, mec_mbps(0))
    radio = P_V2I_W * (t_ul + t_dl)
    close("idle MEC radio", mec_joules(t_ul, t_dl), radio, tol=1e-9)
    # 5.7 J is this airtime with 10^6 bytes per megabit. The scheduler uses 1024^2.
    close("idle MEC radio on the scheduler clock", radio, 5.442172, tol=1e-5)
    check("idle MEC radio is far below local CPU", radio < local_joules(EXAMPLE_IN) / 10.0)
    check("server CPU is not inside MEC", abs(radio - (radio + server)) > 1000.0)

    v_ul = airtime_s(EXAMPLE_IN, 34.594316)
    v_dl = airtime_s(EXAMPLE_OUT, 34.594316)
    v_radio = P_V2V_W * (v_ul + v_dl)
    close("V2V radio on the scheduler clock", v_radio, 2.107045, tol=1e-5)
    close("V2V is local CPU plus that radio", v2v_joules(EXAMPLE_IN, v_ul, v_dl), expect + v_radio, tol=1e-6)
    check("V2V does not save energy", v2v_joules(EXAMPLE_IN, v_ul, v_dl) > local_joules(EXAMPLE_IN))


def test_scheduler_uses_joules_and_keeps_latency():
    env = _env()
    graph = _load(0)
    env._bind_mec_interferers(graph, 0)
    for i in range(graph.task_number):
        graph.pre_task_sets[i] = set()
    task = graph.task_list[0]
    byte = env.resource_cluster.locally_execution_cost(task.processing_data_size)
    close("byte clock still 1 MiB/s", byte, task.processing_data_size / CPU, tol=0.0)
    _, span, energy, ready = env.get_scheduling_cost_step_by_step([(0, 0)], graph)
    close("local latency is the byte clock", span, byte)
    close("local energy is cycles", energy[0], local_joules(task.processing_data_size))
    check("recorded joules are not the latency", abs(energy[0] - span) > 1.0)

    _, span_m, energy_m, _ = env.get_scheduling_cost_step_by_step([(0, 1)], graph)
    t_ul = env.resource_cluster.up_transmission_cost(task.processing_data_size)
    t_dl = env.resource_cluster.dl_transmission_cost(task.transmission_data_size)
    cpu = env.resource_cluster.mec_execution_cost(task.processing_data_size)
    close("MEC latency still includes CPU", span_m, t_ul + cpu + t_dl)
    close("MEC energy is radio only", energy_m[0], mec_joules(t_ul, t_dl))
    old_prx = P_V2I_W * t_ul + 0.05 * t_dl
    check("downlink is not charged at 0.05 W", abs(energy_m[0] - old_prx) > 1e-3)
    check("MEC energy is not 0.4 times the whole hop", abs(energy_m[0] - P_V2I_W * span_m) > 1e-3)

    _, span_v, energy_v, _ = env.get_scheduling_cost_step_by_step([(0, 2)], graph)
    vul = env.resource_cluster.v2v_transmission_cost(task.processing_data_size)
    vdl = env.resource_cluster.v2v_transmission_cost(task.transmission_data_size)
    close("V2V energy is helper CPU plus radio", energy_v[0], v2v_joules(task.processing_data_size, vul, vdl))
    close("helper CPU matches local joules", energy_v[0] - P_V2V_W * (vul + vdl), local_joules(task.processing_data_size))
    check("V2V latency is longer than local", span_v > byte)
    check("no receive-power field", not hasattr(env.resource_cluster, "prx"))
    check("old time-as-energy coefficient is gone", not hasattr(env.resource_cluster, "rho"))
    close("transmit power is 0.4 W", env.resource_cluster.ptx, P_V2I_W, tol=0.0)
    close("V2V power is 0.1 W", env.resource_cluster.ptx_v2v, P_V2V_W, tol=0.0)
    del ready


def test_queue_does_not_add_joules_and_v2v_ignores_n():
    env = _env()
    graph = _load(0)
    env._bind_mec_interferers(graph, 2)
    for i in range(graph.task_number):
        graph.pre_task_sets[i] = set()
    graph.task_list[0].processing_data_size = 80 * CPU
    graph.task_list[0].transmission_data_size = 80 * CPU
    graph.task_list[1].processing_data_size = 80 * CPU
    graph.task_list[1].transmission_data_size = 80 * CPU
    _, _, both, ready = env.get_scheduling_cost_step_by_step([(0, 1), (1, 1)], graph)
    _, _, only_b, ready_b = env.get_scheduling_cost_step_by_step([(1, 1)], graph)
    own = (
        env.resource_cluster.up_transmission_cost(80 * CPU)
        + env.resource_cluster.mec_execution_cost(80 * CPU)
        + env.resource_cluster.dl_transmission_cost(80 * CPU)
    )
    close("queued task keeps its own radio energy", both[1], only_b[0])
    check("the queue does delay that task", ready[1] > ready_b[0] + 1.0)
    check("delay is not billed as transmit time", ready[1] > own + 1.0)

    def once(n_other, action):
        fresh = _load(1)
        env._bind_mec_interferers(fresh, n_other)
        fresh.pre_task_sets[0] = set()
        _, _, energy, _ = env.get_scheduling_cost_step_by_step([(0, action)], fresh)
        return energy[0]

    close("local joules ignore N", once(0, 0), once(7, 0))
    close("V2V joules ignore N", once(0, 2), once(7, 2))
    check("MEC radio grows with N", once(7, 1) > once(0, 1) + 1.0)
    quiet = [once(n, 1) for n in (0, 1, 2, 3, 7)]
    check("more interferers, more MEC joules", quiet == sorted(quiet))


def test_reward_stays_latency_only():
    env = _env()
    env.resource_cluster.latency_weight = 1.0
    env.resource_cluster.energy_weight = 0.0
    env.resource_cluster.deadline_penalty_weight = 0.0
    graph = _load(2)
    env._bind_mec_interferers(graph, 2)
    graph.prioritize_tasks(env.resource_cluster)
    order = list(graph.prioritize_sequence)
    plan = [(int(i), 1) for i in order]
    mx, mn = env.calculate_max_min_runningcost(graph.max_data_size, graph.min_data_size)
    env._set_energy_bounds(graph, order)
    cost, _, _, _ = env.get_scheduling_cost_step_by_step(plan, graph)
    latency = env.score_func(np.asarray(cost, dtype=np.float64), mx, mn)
    rewards, _ = env.get_reward_batch_step_by_step([plan], [graph], [mx], [mn])
    check("zero energy weight drops the joules", np.allclose(rewards[0], latency))
    text = open(TRAINER).read()
    check("trainer latency weight is 1", "latency_weight=1.0" in text)
    check("trainer energy weight is 0", "energy_weight=0.0" in text)
    check("trainer deadline weight is 0", "deadline_penalty_weight=0.0" in text)


def test_dataset_median_matches_the_gap():
    sizes = []
    outs = []
    for i in range(100):
        graph = _load(i)
        for task in graph.task_list:
            sizes.append(task.processing_data_size)
            outs.append(task.transmission_data_size)
    din = float(np.median(sizes))
    dout = float(np.median(outs))
    close("dataset median input", din, 70701056.0, tol=0.0)
    close("dataset median output", dout, 27922432.0, tol=0.0)
    local = local_joules(din)
    radio = mec_joules(airtime_s(din, mec_mbps(0)), airtime_s(dout, mec_mbps(0)))
    close("median local CPU", local, 172.793380864, tol=1e-6)
    close("median idle MEC radio", radio, 5.617770947, tol=1e-6)
    check("this is why a phone leaves local for MEC", local > radio * 20.0)


if __name__ == "__main__":
    test_formula_on_the_contract_example()
    test_scheduler_uses_joules_and_keeps_latency()
    test_queue_does_not_add_joules_and_v2v_ignores_n()
    test_reward_stays_latency_only()
    test_dataset_median_matches_the_gap()
    print("all item-4 checks passed")
