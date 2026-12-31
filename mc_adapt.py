"""Monte Carlo adaptation on the hard makespan.

The LSTM still samples every channel. The return at each step is the
final makespan of that sampled plan. A separate baseline reads the eight
clocks from before the action and is stopped in the actor update.
The reported number is argmax on the hard scheduler after the updates.
"""

import os

import numpy as np
import tensorflow as tf

from policies.decoder_clocks import clock_sequence
from policies.mc_advantage import reinforce_logit_grad


LR = float(os.environ.get("MC_LR", "1e-4"))
BASE_LR = float(os.environ.get("MC_BASE_LR", "1e-3"))
CLIP = float(os.environ.get("MC_CLIP", "1"))
SAMPLES = int(os.environ.get("MC_SAMPLES", "4"))
WARM = int(os.environ.get("MC_WARM", "20"))
SPAN_SCALE = 1000.0


def _score(env, actions):
    spans = []
    graphs = env.task_graphs_batchs[env.task_id]
    count = len(graphs)
    for index, act in enumerate(actions):
        graph = graphs[index % count]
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


def _baseline(clocks):
    """Seconds. The layer itself fits makespan / SPAN_SCALE so Adam can move it."""
    with tf.compat.v1.variable_scope("clock_baseline"):
        hidden = tf.compat.v1.layers.dense(clocks, 64, activation=tf.nn.tanh, name="hidden")
        raw = tf.compat.v1.layers.dense(hidden, 1, activation=None, name="makespan")
        return raw[:, :, 0] * SPAN_SCALE


def _apply(loss, variables, learning_rate, clip):
    grads = tf.gradients(loss, variables)
    pairs = [(grad, var) for grad, var in zip(grads, variables) if grad is not None]
    if not pairs:
        raise RuntimeError("no gradient for %s" % loss.name)
    clipped, grad_norm = tf.clip_by_global_norm([grad for grad, _var in pairs], clip)
    optimizer = tf.compat.v1.train.AdamOptimizer(learning_rate=learning_rate, epsilon=1e-5)
    train_op = optimizer.apply_gradients(list(zip(clipped, [var for _grad, var in pairs])))
    return train_op, grad_norm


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
    print(
        "lr", LR, "base_lr", BASE_LR, "clip", CLIP,
        "samples", SAMPLES, "warm", WARM, flush=True,
    )

    tf.compat.v1.set_random_seed(0)
    np.random.seed(0)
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
    makespan = tf.compat.v1.placeholder(tf.float32, shape=[None], name="makespan_ph")
    clocks = clock_sequence(policy.obs, policy.decoder_targets, policy.network.time_scale)
    baseline = _baseline(clocks)
    advantage = tf.stop_gradient(makespan[:, None] - baseline)
    logp = policy.network.logp()
    actor_loss = tf.reduce_mean(tf.reduce_sum(advantage * logp, axis=1))
    base_error = baseline - makespan[:, None]
    base_loss = tf.reduce_mean(tf.square(base_error / SPAN_SCALE))
    base_mae = tf.reduce_mean(tf.abs(base_error))
    base_mean = tf.reduce_mean(baseline)
    logit_grad = tf.gradients(actor_loss, policy.network.decoder_logits)[0]

    gpu_fraction = float(os.environ.get("GPU_MEM_FRACTION", "0.08"))
    tf_config = tf.compat.v1.ConfigProto()
    tf_config.gpu_options.allow_growth = True
    tf_config.gpu_options.per_process_gpu_memory_fraction = gpu_fraction
    length = np.full((obs.shape[0],), obs.shape[1], dtype=np.int32)

    with tf.compat.v1.Session(config=tf_config) as sess:
        sess.run(tf.compat.v1.global_variables_initializer())
        policy.load_variables(load_path=ckpt)
        existing = set(tf.compat.v1.global_variables())
        actor_op, actor_norm = _apply(actor_loss, policy.get_trainable_variables(), LR, CLIP)
        base_vars = tf.compat.v1.get_collection(
            tf.compat.v1.GraphKeys.TRAINABLE_VARIABLES, "clock_baseline")
        base_op, _base_norm = _apply(base_loss, base_vars, BASE_LR, 10.0)
        train_op = tf.group(base_op, actor_op)
        fresh = [var for var in tf.compat.v1.global_variables() if var not in existing]
        sess.run(tf.compat.v1.variables_initializer(fresh))

        def sample_once():
            actions = sess.run(
                policy.network.sample_decoder_prediction,
                feed_dict={policy.obs: obs, policy.decoder_full_length: length},
            )
            return np.asarray(actions, dtype=np.int32)

        def sample_k():
            return np.concatenate([sample_once() for _ in range(SAMPLES)], axis=0)

        def feed(actions, spans):
            copies = actions.shape[0] // obs.shape[0]
            tiled = np.tile(obs, (copies, 1, 1))
            full = np.full((actions.shape[0],), obs.shape[1], dtype=np.int32)
            return {
                policy.obs: tiled,
                policy.decoder_targets: actions,
                policy.decoder_inputs: _shift(actions),
                policy.decoder_full_length: full,
                makespan: np.asarray(spans, dtype=np.float32),
            }

        def decode():
            actions = sess.run(
                policy.network.greedy_decoder_prediction,
                feed_dict={policy.obs: obs, policy.decoder_full_length: length},
            )
            return np.asarray(actions, dtype=np.int32)

        held = sample_once()
        held_span = _score(env, held)
        fetched_logits, fetched_adv, fetched_grad, fetched_base = sess.run(
            [policy.network.decoder_logits, advantage, logit_grad, baseline],
            feed_dict=feed(held, held_span),
        )
        numpy_grad = reinforce_logit_grad(fetched_logits, held, fetched_adv)
        scaled = fetched_grad * float(held.shape[0])
        gap = float(np.max(np.abs(scaled - numpy_grad)))
        scale = max(1.0, float(np.max(np.abs(numpy_grad))))
        print("GRAD_MATCH", gap / scale, "sampled", float(np.mean(held_span)), flush=True)
        if gap / scale > 1e-3:
            raise RuntimeError("actor gradient is not the makespan score function: %.6g" % (gap / scale))
        if not np.isfinite(fetched_grad).all():
            raise RuntimeError("actor gradient is not finite")

        for warm in range(WARM):
            warm_actions = sample_k()
            warm_span = _score(env, warm_actions)
            _unused, mae, mean_b = sess.run(
                [base_op, base_mae, base_mean],
                feed_dict=feed(warm_actions, warm_span),
            )
            print(
                "BASEWARM %d mae %.4f baseline %.4f sampled %.4f"
                % (warm, float(mae), float(mean_b), float(np.mean(warm_span))),
                flush=True,
            )

        for itr in range(n_itr):
            actions = sample_k()
            spans = _score(env, actions)
            _unused, gnorm, mae = sess.run(
                [train_op, actor_norm, base_mae],
                feed_dict=feed(actions, spans),
            )
            after = decode()
            official = _score(env, after)
            mix = _mix(after)
            print(
                "MCITR %d argmax %.4f greedy %.4f gap %+.4f grad %.4f sampled %.4f mae %.4f mix %.3f %.3f %.3f"
                % (
                    itr,
                    float(np.mean(official)),
                    greedy_mean,
                    float(np.mean(official) - greedy_mean),
                    float(gnorm),
                    float(np.mean(spans)),
                    float(mae),
                    mix[0], mix[1], mix[2],
                ),
                flush=True,
            )

        final = _score(env, decode())
        print(
            "MCDONE argmax %.6f greedy %.6f gap %+.6f"
            % (float(np.mean(final)), greedy_mean, float(np.mean(final) - greedy_mean)),
            flush=True,
        )


if __name__ == "__main__":
    main()
