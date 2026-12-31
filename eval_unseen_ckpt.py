"""Adapt the latest clocks checkpoint for 100 steps on held-out task 4.

Reward during adaptation is latency only, matching training.
Energy and deadline miss are measured afterwards and do not enter the update.
Greedy and HEFT are the three-channel planners on the same graphs and the same N.
"""
import os
import sys

import numpy as np
import tensorflow as tf

from env.mec_offloaing_envs.channel import IDLE_MEC_MBPS, IDLE_V2V_MBPS
from env.mec_offloaing_envs.deadlines import deadline_penalty
from env.mec_offloaing_envs.energy import local_joules, mec_joules, v2v_joules
from env.mec_offloaing_envs.offloading_env import OffloadingEnvironment, Resources
from policies.meta_seq2seq_policy import Seq2SeqPolicy
from samplers.seq2seq_sampler import Seq2SeqSampler
from samplers.seq2seq_sampler_process import Seq2SeSamplerProcessor
from baselines.vf_baseline import ValueFunctionBaseline
from meta_algos.ppo_offloading import PPO
from utils import logger

TASK = "./env/mec_offloaing_envs/data/meta_offloading_20/offload_random20_4/random.20."
N_ADAPT = 100
BATCH = 1000
LATE_EPS = 1e-6


def latest_ckpt():
    explicit = os.environ.get("MRLCO_CKPT", "").strip()
    if explicit:
        return explicit
    folder = os.environ.get("MRLCO_CKPT_DIR", "./meta_model_clocks")
    best_n = -1
    best = None
    for name in os.listdir(folder):
        if not (name.startswith("meta_model_") and name.endswith(".ckpt")):
            continue
        stem = name[len("meta_model_"):-len(".ckpt")]
        if not stem.isdigit():
            continue
        n = int(stem)
        if n > best_n:
            best_n = n
            best = os.path.join(folder, name)
    if best is None:
        raise RuntimeError("no numbered checkpoint in %s" % folder)
    return best


def score_plans(env, plans):
    energy = local_cpu = mec_radio = v2v_cpu = v2v_radio = 0.0
    span_sum = 0.0
    tasks = misses = 0
    penalty = 0.0
    late_s = 0.0
    graph_miss = 0
    dg_miss = 0
    mix = np.zeros(3, dtype=np.int64)
    gaps = []
    finishes = []
    for plan, graph, reported in plans:
        _, span, step_energy, ready = env.get_scheduling_cost_step_by_step(plan, graph)
        if reported is not None:
            gaps.append(abs(float(span) - float(reported)))
        split = 0.0
        missed = 0
        for (task_id, action), ready_s, joules in zip(plan, ready, step_energy):
            task = graph.task_list[task_id]
            nbytes = task.processing_data_size
            mix[int(action)] += 1
            if action == 0:
                part = local_joules(nbytes)
                local_cpu += part
            elif action == 2:
                t_ul = env.resource_cluster.v2v_transmission_cost(nbytes)
                t_dl = env.resource_cluster.v2v_transmission_cost(task.transmission_data_size)
                radio = v2v_joules(nbytes, t_ul, t_dl) - local_joules(nbytes)
                cpu = local_joules(nbytes)
                part = cpu + radio
                v2v_cpu += cpu
                v2v_radio += radio
            else:
                t_ul = env.resource_cluster.up_transmission_cost(nbytes)
                t_dl = env.resource_cluster.dl_transmission_cost(task.transmission_data_size)
                part = mec_joules(t_ul, t_dl)
                mec_radio += part
            split += part
            late = float(ready_s) - float(task.deadline_s)
            if late > LATE_EPS:
                missed += 1
                late_s += late
            penalty += deadline_penalty(task, ready_s)
        if abs(split - float(np.sum(step_energy))) > 1e-3:
            raise AssertionError("energy split mismatch")
        energy += split
        span_sum += float(span)
        finishes.append(float(span))
        tasks += len(plan)
        misses += missed
        if missed:
            graph_miss += 1
        if float(span) > float(graph.D_G) + LATE_EPS:
            dg_miss += 1
    n = len(plans)
    mix_frac = (mix / mix.sum()).tolist()
    return {
        "n": n,
        "span": span_sum / n,
        "span_std": float(np.std(finishes)),
        "energy": energy / n,
        "local_cpu": local_cpu / n,
        "mec_radio": mec_radio / n,
        "v2v_cpu": v2v_cpu / n,
        "v2v_radio": v2v_radio / n,
        "task_miss": misses / float(tasks),
        "misses": misses,
        "tasks": tasks,
        "mean_late_if_miss": (late_s / misses) if misses else 0.0,
        "penalty_per_task": penalty / float(tasks),
        "graphs_with_task_miss": graph_miss / float(n),
        "graphs_over_dg": dg_miss / float(n),
        "mix": mix_frac,
        "max_gap": max(gaps) if gaps else 0.0,
    }


def show(name, stats):
    print(name)
    print("  n", stats["n"])
    print("  span %.6f std %.6f" % (stats["span"], stats["span_std"]))
    print("  energy %.6f" % stats["energy"])
    print("  local_cpu %.6f mec_radio %.6f v2v_cpu %.6f v2v_radio %.6f" % (
        stats["local_cpu"], stats["mec_radio"], stats["v2v_cpu"], stats["v2v_radio"]))
    print("  task_miss %.6f (%d/%d) late_if_miss %.6f penalty_per_task %.6f" % (
        stats["task_miss"], stats["misses"], stats["tasks"],
        stats["mean_late_if_miss"], stats["penalty_per_task"]))
    print("  graphs_with_task_miss %.6f graphs_over_dg %.6f" % (
        stats["graphs_with_task_miss"], stats["graphs_over_dg"]))
    print("  mix", stats["mix"])
    print("  sched_gap", stats["max_gap"])
    sys.stdout.flush()


def planner_plans(env, kind):
    graphs = env.task_graphs_batchs[0]
    if kind == "greedy":
        plans, _ = env.greedy_solution()
        chosen = plans[0]
    else:
        plans, _ = env.heft_solution()
        chosen = plans[0]
    return [(plan, graph, None) for plan, graph in zip(chosen, graphs)]


def path_plans(env, paths):
    graphs = env.task_graphs_batchs[0]
    out = []
    for i, path in enumerate(paths):
        graph = graphs[i % len(graphs)]
        actions = np.asarray(path["actions"]).reshape(-1)
        order = [int(t) for t in graph.prioritize_sequence]
        if len(actions) != len(order):
            raise AssertionError("action length %d vs order %d" % (len(actions), len(order)))
        plan = [(tid, int(actions[k])) for k, tid in enumerate(order)]
        out.append((plan, graph, float(np.squeeze(path["finish_time"]))))
    return out


def main():
    logger.configure(
        dir=os.environ.get("MRLCO_LOG_DIR", "./meta_eval_unseen4_log/"),
        format_strs=["stdout", "log", "csv"],
    )
    ckpt = latest_ckpt()
    print("checkpoint", ckpt)
    sys.stdout.flush()

    resource = Resources(
        mec_process_capable=(5.0 * 1024 * 1024),
        mobile_process_capable=(1.0 * 1024 * 1024),
        bandwidth_up=IDLE_MEC_MBPS,
        bandwidth_dl=IDLE_MEC_MBPS,
        bandwidth_v2v=IDLE_V2V_MBPS,
        latency_weight=1.0,
        energy_weight=0.0,
        deadline_penalty_weight=0.0,
    )
    env = OffloadingEnvironment(
        resource_cluster=resource,
        batch_size=100,
        graph_number=100,
        graph_file_paths=[TASK],
        time_major=False,
        interferer_rng=np.random.RandomState(0),
    )
    env.set_task(0)
    print("task", TASK, "graphs", len(env.task_graphs_batchs[0]))
    show("greedy", score_plans(env, planner_plans(env, "greedy")))
    show("heft", score_plans(env, planner_plans(env, "heft")))

    policy = Seq2SeqPolicy(
        obs_dim=env.input_dim, encoder_units=128, decoder_units=128, vocab_size=3, name="core_policy"
    )
    sampler = Seq2SeqSampler(
        env, policy, rollouts_per_meta_task=1, max_path_length=20000, parallel=False
    )
    processor = Seq2SeSamplerProcessor(
        baseline=ValueFunctionBaseline(),
        discount=0.99,
        gae_lambda=0.95,
        normalize_adv=True,
        positive_adv=False,
    )
    algo = PPO(
        policy=policy,
        meta_sampler=sampler,
        meta_sampler_process=processor,
        lr=5e-4,
        num_inner_grad_steps=1,
        clip_value=0.3,
        max_grad_norm=0.5,
    )

    gpu_fraction = float(os.environ.get("GPU_MEM_FRACTION", "0.05"))
    tf_config = tf.compat.v1.ConfigProto()
    tf_config.gpu_options.allow_growth = True
    tf_config.gpu_options.per_process_gpu_memory_fraction = gpu_fraction
    with tf.compat.v1.Session(config=tf_config) as sess:
        sess.run(tf.compat.v1.global_variables_initializer())
        policy.load_variables(ckpt)
        print("loaded", ckpt)
        sys.stdout.flush()
        for itr in range(N_ADAPT):
            paths = sampler.obtain_samples(log=False)
            if len(paths) != BATCH:
                raise AssertionError("expected %d paths, got %d" % (BATCH, len(paths)))
            samples = processor.process_samples(paths, log=False)
            latency = float(np.mean(samples["finish_time"]))
            mix = np.bincount(np.asarray(samples["actions"]).reshape(-1), minlength=3)
            mix = mix / mix.sum()
            losses, values = algo.UpdatePPOTarget(samples, batch_size=BATCH)
            print(
                "adapt %d latency %.6f mix %s pg %.6g vf %.6g"
                % (itr, latency, np.array2string(mix, precision=4), float(np.mean(losses)), float(np.mean(values)))
            )
            sys.stdout.flush()
        final_paths = sampler.obtain_samples(log=False)
        if len(final_paths) != BATCH:
            raise AssertionError("expected %d final paths, got %d" % (BATCH, len(final_paths)))
        show("policy_after_100", score_plans(env, path_plans(env, final_paths)))
    print("eval done")
    sys.stdout.flush()


if __name__ == "__main__":
    main()
