"""One held-out task. Inner step is a makespan gradient through the scheduler.

The LSTM still emits the three channel scores. The forward schedule
executes one channel. The backward pass is a straight-through relaxation.
Test score is argmax on the hard scheduler, after the adaptation steps.
"""

import os

import numpy as np
import tensorflow as tf

from policies.diff_scheduler import straight_through_makespan


GATE_TAU = float(os.environ.get("DIFF_TAU", "5"))
MAX_TAU = float(os.environ.get("MAX_TAU", "30"))
LR = float(os.environ.get("DIFF_LR", "1e-4"))
CLIP = float(os.environ.get("DIFF_CLIP", "1"))


def _score(env, actions):
    spans = []
    graphs = env.task_graphs_batchs[env.task_id]
    for graph, act in zip(graphs, actions):
        plan = [(int(task_id), int(a)) for a, task_id in zip(act, graph.prioritize_sequence)]
        _, span, _, _ = env.get_scheduling_cost_step_by_step(plan, graph)
        spans.append(float(span))
    return np.asarray(spans, dtype=np.float64)


def _shift(actions):
    blank = np.zeros((actions.shape[0], 1), dtype=np.int32)
    return np.concatenate([blank, actions[:, :-1]], axis=1)


def _mix(actions):
    flat = np.asarray(actions).reshape(-1)
    return [float(np.mean(flat == channel)) for channel in (0, 1, 2)]


def main():
    from env.mec_offloaing_envs.channel import IDLE_MEC_MBPS, IDLE_V2V_MBPS
    from env.mec_offloaing_envs.offloading_env import OffloadingEnvironment, Resources
    from policies.meta_seq2seq_policy import Seq2SeqPolicy

    graph_path = os.environ.get(
        "MRLCO_EVAL_GRAPH",
        "./env/mec_offloaing_envs/data/meta_offloading_20/offload_random20_4/random.20.",
    )
    n_itr = int(os.environ.get("MRLCO_N_ITR", "100"))
    ckpt = os.environ.get("MRLCO_CKPT", "./meta_model_clocks/meta_model_1800.ckpt")
    print("graph", graph_path, flush=True)
    print("checkpoint", ckpt, flush=True)
    print("gate_tau", GATE_TAU, "max_tau", MAX_TAU, "lr", LR, "clip", CLIP, flush=True)

    resource_cluster = Resources(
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
        resource_cluster=resource_cluster,
        batch_size=100,
        graph_number=100,
        graph_file_paths=[graph_path],
        time_major=False,
        interferer_rng=np.random.RandomState(0),
    )
    env.set_task(0)
    obs = np.asarray(env.encoder_batchs[0], dtype=np.float32)
    _plans, greedy_batch = env.greedy_solution()
    greedy_mean = float(np.mean(greedy_batch[0]))
    print("GREEDY", greedy_mean, flush=True)

    print("building graph", flush=True)
    policy = Seq2SeqPolicy(
        obs_dim=int(obs.shape[-1]),
        encoder_units=128,
        decoder_units=128,
        vocab_size=3,
        name="core_policy",
    )
    span = straight_through_makespan(
        policy.obs,
        policy.network.decoder_logits,
        policy.decoder_targets,
        GATE_TAU,
        MAX_TAU,
    )
    loss = tf.reduce_mean(span)
    logit_grad = tf.gradients(loss, policy.network.decoder_logits)[0]
    channel_grad = tf.reduce_mean(tf.abs(logit_grad), axis=[0, 1])
    soft = tf.nn.softmax(policy.network.decoder_logits / GATE_TAU)
    max_prob = tf.reduce_mean(tf.reduce_max(soft, axis=-1))

    gpu_fraction = float(os.environ.get("GPU_MEM_FRACTION", "0.08"))
    tf_config = tf.compat.v1.ConfigProto()
    tf_config.gpu_options.allow_growth = True
    tf_config.gpu_options.per_process_gpu_memory_fraction = gpu_fraction
    length = np.full((obs.shape[0],), obs.shape[1], dtype=np.int32)

    with tf.compat.v1.Session(config=tf_config) as sess:
        sess.run(tf.compat.v1.global_variables_initializer())
        policy.load_variables(load_path=ckpt)
        # Adam slots are named under the policy variables. Build them after
        # the checkpoint load, or load_variables looks for keys that were
        # never saved.
        existing = set(tf.compat.v1.global_variables())
        variables = policy.get_trainable_variables()
        grads = tf.gradients(loss, variables)
        pairs = [(grad, var) for grad, var in zip(grads, variables) if grad is not None]
        clipped, grad_norm = tf.clip_by_global_norm([grad for grad, _var in pairs], CLIP)
        optimizer = tf.compat.v1.train.AdamOptimizer(learning_rate=LR, epsilon=1e-5)
        train_op = optimizer.apply_gradients(list(zip(clipped, [var for _grad, var in pairs])))
        fresh = [var for var in tf.compat.v1.global_variables() if var not in existing]
        sess.run(tf.compat.v1.variables_initializer(fresh))

        def decode():
            actions = sess.run(
                policy.network.greedy_decoder_prediction,
                feed_dict={policy.obs: obs, policy.decoder_full_length: length},
            )
            return np.asarray(actions, dtype=np.int32)

        def feed(actions):
            return {
                policy.obs: obs,
                policy.decoder_targets: actions,
                policy.decoder_inputs: _shift(actions),
                policy.decoder_full_length: length,
            }

        actions = decode()
        tf_span, ch_grad, prob = sess.run([span, channel_grad, max_prob], feed_dict=feed(actions))
        env_span = _score(env, actions)
        gap = float(np.max(np.abs(tf_span - env_span)))
        print("FORWARD_MATCH", gap, flush=True)
        print(
            "GRAD_CHANNELS",
            float(ch_grad[0]),
            float(ch_grad[1]),
            float(ch_grad[2]),
            "max_prob",
            float(prob),
            flush=True,
        )
        rng = np.random.RandomState(2)
        random_actions = rng.randint(0, 3, size=actions.shape).astype(np.int32)
        tf_random = sess.run(span, feed_dict=feed(random_actions))
        random_gap = float(np.max(np.abs(tf_random - _score(env, random_actions))))
        print("RANDOM_MATCH", random_gap, flush=True)
        if gap > 1e-2 or random_gap > 1e-2:
            raise RuntimeError(
                "straight-through forward disagrees with the scheduler: greedy %.6g random %.6g"
                % (gap, random_gap)
            )
        if float(np.min(ch_grad)) <= 0.0:
            raise RuntimeError("a channel received no makespan gradient")

        for itr in range(n_itr):
            actions = decode()
            _unused, gnorm = sess.run([train_op, grad_norm], feed_dict=feed(actions))
            after = decode()
            official = _score(env, after)
            mix = _mix(after)
            print(
                "DIFFITR %d argmax %.4f greedy %.4f gap %+.4f grad %.4f mix %.3f %.3f %.3f"
                % (
                    itr,
                    float(np.mean(official)),
                    greedy_mean,
                    float(np.mean(official) - greedy_mean),
                    float(gnorm),
                    mix[0], mix[1], mix[2],
                ),
                flush=True,
            )

        final = _score(env, decode())
        print(
            "DIFFDONE argmax %.6f greedy %.6f gap %+.6f"
            % (float(np.mean(final)), greedy_mean, float(np.mean(final) - greedy_mean)),
            flush=True,
        )


if __name__ == "__main__":
    main()
