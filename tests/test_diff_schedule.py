"""Hard scheduler matches the environment. Soft relaxation has a slope."""

import os
import sys
import types
import importlib.util

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)

from policies.diff_schedule_ref import hard_makespan, matches_apply_decision, soft_makespan


def check(name, cond):
    if not cond:
        raise AssertionError(name)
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
    from env.mec_offloaing_envs.channel import IDLE_MEC_MBPS, IDLE_V2V_MBPS
    return OffloadingEnvironment(
        resource_cluster=Resources(
            mec_process_capable=(5.0 * 1024 * 1024),
            mobile_process_capable=(1.0 * 1024 * 1024),
            bandwidth_up=IDLE_MEC_MBPS,
            bandwidth_dl=IDLE_MEC_MBPS,
            bandwidth_v2v=IDLE_V2V_MBPS,
        ),
        batch_size=100,
        graph_number=100,
        graph_file_paths=[
            os.path.join(
                ROOT,
                "env/mec_offloaing_envs/data/meta_offloading_20/offload_random20_4/random.20.",
            )
        ],
        time_major=False,
        interferer_rng=np.random.RandomState(0),
    )


def _score(env, actions):
    spans = []
    graphs = env.task_graphs_batchs[0]
    for graph, act in zip(graphs, actions):
        plan = [(int(task_id), int(a)) for a, task_id in zip(act, graph.prioritize_sequence)]
        _, span, _, _ = env.get_scheduling_cost_step_by_step(plan, graph)
        spans.append(float(span))
    return np.asarray(spans, dtype=np.float64)


def test_hard_matches_environment():
    env = _env()
    obs = np.asarray(env.encoder_batchs[0], dtype=np.float64)
    plans, finish = env.greedy_solution()
    greedy = np.asarray([[int(a) for _, a in plan] for plan in plans[0]], dtype=np.int32)
    check("task 4 seed 0 greedy mean", abs(float(np.mean(finish[0])) - 683.2508208724826) < 1e-6)
    check("branch matches apply_decision", matches_apply_decision(obs, greedy) < 1e-6)
    spans = hard_makespan(obs, greedy)
    check("hard makespan matches greedy", np.allclose(spans, finish[0], atol=1e-3, rtol=0.0))
    check("hard makespan matches scheduler", np.allclose(spans, _score(env, greedy), atol=1e-3, rtol=0.0))
    rng = np.random.RandomState(2)
    random_actions = rng.randint(0, 3, size=greedy.shape).astype(np.int32)
    check("random branch matches", matches_apply_decision(obs, random_actions) < 1e-6)
    check(
        "random makespan matches scheduler",
        np.allclose(hard_makespan(obs, random_actions), _score(env, random_actions), atol=1e-3, rtol=0.0),
    )


def test_unused_channel_has_slope():
    env = _env()
    obs = np.asarray(env.encoder_batchs[0][0], dtype=np.float64)
    logits = np.zeros((20, 3), dtype=np.float64)
    base = soft_makespan(obs, logits, gate_tau=5.0, max_tau=30.0)
    slopes = []
    eps = 1e-2
    for step in (0, 7, 19):
        for channel in (0, 1, 2):
            bumped = np.array(logits, copy=True)
            bumped[step, channel] += eps
            slopes.append((soft_makespan(obs, bumped, 5.0, 30.0) - base) / eps)
    slopes = np.asarray(slopes, dtype=np.float64)
    print("soft slopes", np.array2string(slopes, precision=4))
    check("uniform logits move the soft makespan", np.max(np.abs(slopes)) > 1e-3)
    check("every probed channel has a slope", np.min(np.abs(slopes)) > 1e-6)


if __name__ == "__main__":
    test_hard_matches_environment()
    test_unused_channel_has_slope()
    print("all ok")
