"""Item 1: fixed 100 m idle rates. No TensorFlow required."""
import math
import os
import sys
import types
import importlib.util

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)

from env.mec_offloaing_envs.channel import (
    B_HZ,
    IDLE_MEC_MBPS,
    IDLE_V2V_MBPS,
    L_METERS,
    NOISE_W,
    P_V2I_W,
    P_V2V_W,
    THETA,
    airtime_s,
    channel_gain,
    rate_mbps,
    sinr,
)
from env.mec_offloaing_envs.offloading_task_graph import OffloadingTaskGraph


def check(name, cond):
    if not cond:
        raise AssertionError(name)
    print("ok", name)


def close(name, got, want, tol=1e-9):
    if abs(got - want) > tol:
        raise AssertionError("%s got %.12g want %.12g" % (name, got, want))
    print("ok", name, "%.6f" % got)


def test_table():
    check("distance fixed", L_METERS == 100.0)
    check("theta", THETA == 4.0)
    check("noise", NOISE_W == 1e-10)
    check("powers", P_V2I_W == 0.4 and P_V2V_W == 0.1)
    check("bandwidth 10 MHz", B_HZ == 10e6)
    close("gain", channel_gain(), 1e-8)
    close("sinr mec", sinr(P_V2I_W, 0), 40.0)
    close("sinr v2v", sinr(P_V2V_W, 0), 10.0)
    close("mec mbps", IDLE_MEC_MBPS, 10.0 * math.log2(41.0))
    close("v2v mbps", IDLE_V2V_MBPS, 10.0 * math.log2(11.0))
    close("mec rounded contract", IDLE_MEC_MBPS, 53.575520, tol=1e-5)
    close("v2v rounded contract", IDLE_V2V_MBPS, 34.594316, tol=1e-5)
    close("stable mec", rate_mbps(P_V2I_W, 0), IDLE_MEC_MBPS, tol=0.0)
    close("stable v2v", rate_mbps(P_V2V_W, 0), IDLE_V2V_MBPS, tol=0.0)


def test_airtime_identity():
    nbytes = 80 * 1024 * 1024
    want = 80.0 * 8.0 / IDLE_MEC_MBPS
    close("80 MiB mec airtime", airtime_s(nbytes, IDLE_MEC_MBPS), want)
    want_v = 80.0 * 8.0 / IDLE_V2V_MBPS
    close("80 MiB v2v airtime", airtime_s(nbytes, IDLE_V2V_MBPS), want_v)
    check("not the rounded 53.6", abs(IDLE_MEC_MBPS - 53.6) > 1e-3)


def test_one_graph_one_rate():
    path = os.path.join(
        ROOT,
        "env/mec_offloaing_envs/data/meta_offloading_20/offload_random20_4/random.20.0.gv",
    )
    graph = OffloadingTaskGraph(path)
    rates = []
    for task in graph.task_list:
        t_ul = airtime_s(task.processing_data_size, IDLE_MEC_MBPS)
        t_dl = airtime_s(task.transmission_data_size, IDLE_MEC_MBPS)
        rates.append(task.processing_data_size / t_ul)
        rates.append(task.transmission_data_size / t_dl)
    check("twenty tasks", graph.task_number == 20)
    check("one rate on uplink and downlink", max(rates) - min(rates) < 1e-6)


def _load_resources():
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


def test_scheduler_uses_idle_rate():
    OffloadingEnvironment, Resources = _load_resources()
    cluster = Resources(
        mec_process_capable=(5.0 * 1024 * 1024),
        mobile_process_capable=(1.0 * 1024 * 1024),
    )
    close("default uplink", cluster.bandwidth_up, IDLE_MEC_MBPS, tol=0.0)
    close("default downlink", cluster.bandwidth_dl, IDLE_MEC_MBPS, tol=0.0)
    close("default v2v", cluster.bandwidth_v2v, IDLE_V2V_MBPS, tol=0.0)
    nbytes = 80 * 1024 * 1024
    close(
        "scheduler uplink",
        cluster.up_transmission_cost(nbytes),
        airtime_s(nbytes, IDLE_MEC_MBPS),
        tol=0.0,
    )
    close(
        "scheduler downlink",
        cluster.dl_transmission_cost(int(0.4 * nbytes)),
        airtime_s(int(0.4 * nbytes), IDLE_MEC_MBPS),
        tol=0.0,
    )
    close(
        "scheduler v2v",
        cluster.v2v_transmission_cost(nbytes),
        airtime_s(nbytes, IDLE_V2V_MBPS),
        tol=0.0,
    )
    close("local cpu untouched", cluster.locally_execution_cost(nbytes), 80.0)
    close("mec cpu untouched", cluster.mec_execution_cost(nbytes), 16.0)
    close("helper cpu untouched", cluster.v2v_execution_cost(nbytes), 80.0)

    path = os.path.join(
        ROOT,
        "env/mec_offloaing_envs/data/meta_offloading_20/offload_random20_4/random.20.0.gv",
    )
    graph = OffloadingTaskGraph(path)
    env = OffloadingEnvironment.__new__(OffloadingEnvironment)
    env.resource_cluster = cluster
    task = graph.task_list[0]
    saved = graph.pre_task_sets[0]
    graph.pre_task_sets[0] = set()
    _, makespan, _, ready = env.get_scheduling_cost_step_by_step([(0, 1)], graph)
    graph.pre_task_sets[0] = saved
    expect = (
        cluster.up_transmission_cost(task.processing_data_size)
        + cluster.mec_execution_cost(task.processing_data_size)
        + cluster.dl_transmission_cost(task.transmission_data_size)
    )
    close("single mec hop makespan", makespan, expect, tol=1e-6)
    close("ready matches makespan", ready[0], expect, tol=1e-6)


if __name__ == "__main__":
    test_table()
    test_airtime_identity()
    test_one_graph_one_rate()
    test_scheduler_uses_idle_rate()
    print("all item-1 checks passed")
