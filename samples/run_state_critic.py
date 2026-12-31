"""Task-4 PPO whose value is a separate pre-action critic.

The actor is still the existing LSTM. This file does not edit it.
Value regression cannot move the actor: critic inputs are stop-gradient
and the actor loss has no value term.
"""

import os

import numpy as np
import tensorflow as tf

from utils.utils import discount_cumsum, explained_variance_1d


def _install_prelogit_capture():
    """Stack the decoder vector from before the 3-logit projection.

    The stock BasicDecoder throws that vector away. Patching the class
    here leaves the source file unchanged. rnn_output and sample_id stay
    what the actor already uses.
    """
    from tensorflow.python.framework import ops
    import tensorflow.contrib.seq2seq as s2s
    from collections import namedtuple

    captured = namedtuple("CapturedDecoderOutput", ["rnn_output", "sample_id", "pre_logit"])
    decoder_cls = s2s.BasicDecoder
    orig_size = decoder_cls.output_size.fget
    orig_dtype = decoder_cls.output_dtype.fget

    def output_size(self):
        base = orig_size(self)
        return captured(base.rnn_output, base.sample_id, self._cell.output_size)

    def output_dtype(self):
        base = orig_dtype(self)
        return captured(base.rnn_output, base.sample_id, tf.float32)

    def step(self, time, inputs, state, name=None):
        with ops.name_scope(name, "BasicDecoderStep", (time, inputs, state)):
            cell_outputs, cell_state = self._cell(inputs, state)
            pre = cell_outputs
            if self._output_layer is not None:
                cell_outputs = self._output_layer(pre)
            sample_ids = self._helper.sample(time=time, outputs=cell_outputs, state=cell_state)
            finished, next_inputs, next_state = self._helper.next_inputs(
                time=time, outputs=cell_outputs, state=cell_state, sample_ids=sample_ids,
            )
            outputs = captured(cell_outputs, sample_ids, pre)
            return outputs, next_state, next_inputs, finished

    decoder_cls.output_size = property(output_size)
    decoder_cls.output_dtype = property(output_dtype)
    decoder_cls.step = step


def _gae(rewards, values, discount, lam):
    advantages = np.zeros_like(rewards, dtype=np.float64)
    for index in range(rewards.shape[0]):
        baseline = np.append(values[index], 0.0)
        deltas = rewards[index] + discount * baseline[1:] - baseline[:-1]
        advantages[index] = discount_cumsum(deltas, discount * lam)
    return advantages


def _returns(rewards, discount):
    out = np.zeros_like(rewards, dtype=np.float64)
    for index in range(rewards.shape[0]):
        out[index] = discount_cumsum(rewards[index], discount)
    return out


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


def _critic(pre, encoder, clocks):
    pre = tf.stop_gradient(pre)
    encoder = tf.stop_gradient(encoder)
    clocks = tf.stop_gradient(clocks)
    steps = tf.shape(encoder)[1]
    suffix = tf.cumsum(encoder[:, ::-1, :], axis=1)[:, ::-1, :]
    counts = tf.cast(tf.range(steps, 0, -1), tf.float32)
    remaining = suffix / counts[None, :, None]
    graph = tf.reduce_mean(encoder, axis=1, keepdims=True)
    graph = tf.tile(graph, [1, steps, 1])
    index = tf.linspace(0.0, 1.0, 20)
    index = tf.tile(tf.reshape(index, [1, 20, 1]), [tf.shape(encoder)[0], 1, 1])
    current = encoder
    features = tf.concat([pre, current, graph, remaining, clocks, index], axis=-1)
    with tf.compat.v1.variable_scope("state_critic"):
        hidden = tf.compat.v1.layers.dense(features, 128, activation=tf.nn.tanh, name="hidden")
        raw = tf.compat.v1.layers.dense(hidden, 1, activation=None, name="value")
        return raw[:, :, 0]


def main():
    _install_prelogit_capture()
    from env.mec_offloaing_envs.channel import IDLE_MEC_MBPS, IDLE_V2V_MBPS
    from env.mec_offloaing_envs.offloading_env import OffloadingEnvironment, Resources
    from policies.decoder_clocks import clock_sequence
    from policies.meta_seq2seq_policy import Seq2SeqPolicy
    from samplers.seq2seq_sampler import Seq2SeqSampler

    graph_path = os.environ.get(
        "MRLCO_EVAL_GRAPH",
        "./env/mec_offloaing_envs/data/meta_offloading_20/offload_random20_4/random.20.",
    )
    n_itr = int(os.environ.get("MRLCO_N_ITR", "100"))
    warm = int(os.environ.get("CRITIC_WARM", "20"))
    ckpt = os.environ.get("MRLCO_CKPT", "./meta_model_clocks/meta_model_1800.ckpt")
    holdout = 200
    discount = 0.99
    lam = 0.95
    print("TAG CRITIC warm", warm, "lambda", lam, flush=True)
    print("graph", graph_path, flush=True)
    print("checkpoint", ckpt, flush=True)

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
    obs0 = np.asarray(env.encoder_batchs[0], dtype=np.float32)
    _plans, greedy_batch = env.greedy_solution()
    greedy_mean = float(np.mean(greedy_batch[0]))
    print("GREEDY", greedy_mean, flush=True)

    print("building graph", flush=True)
    policy = Seq2SeqPolicy(
        obs_dim=int(obs0.shape[-1]),
        encoder_units=128,
        decoder_units=128,
        vocab_size=3,
        name="core_policy",
    )
    if not hasattr(policy.network.decoder_outputs, "pre_logit"):
        raise RuntimeError("pre-logit capture did not attach to the train decoder")
    clocks = clock_sequence(policy.obs, policy.decoder_targets, policy.network.time_scale)
    value = _critic(policy.network.decoder_outputs.pre_logit, policy.network.encoder_outputs, clocks)
    returns_ph = tf.compat.v1.placeholder(tf.float32, shape=[None, None], name="returns_ph")
    adv_ph = tf.compat.v1.placeholder(tf.float32, shape=[None, None], name="adv_ph")
    old_logits = tf.compat.v1.placeholder(tf.float32, shape=[None, None, 3], name="old_logits_ph")
    critic_loss = tf.reduce_mean(tf.square(value - returns_ph))
    critic_mae = tf.reduce_mean(tf.abs(value - returns_ph))
    new_logits = policy.network.decoder_logits
    ratio = policy.distribution.likelihood_ratio_sym(policy.decoder_targets, old_logits, new_logits)
    clipped = tf.minimum(
        ratio * adv_ph,
        tf.clip_by_value(ratio, 1.0 - 0.3, 1.0 + 0.3) * adv_ph,
    )
    actor_loss = -tf.reduce_mean(clipped)

    sampler = Seq2SeqSampler(
        env, policy, rollouts_per_meta_task=1, max_path_length=20000, parallel=False,
    )
    gpu_fraction = float(os.environ.get("GPU_MEM_FRACTION", "0.08"))
    tf_config = tf.compat.v1.ConfigProto()
    tf_config.gpu_options.allow_growth = True
    tf_config.gpu_options.per_process_gpu_memory_fraction = gpu_fraction
    length0 = np.full((obs0.shape[0],), obs0.shape[1], dtype=np.int32)

    with tf.compat.v1.Session(config=tf_config) as sess:
        sess.run(tf.compat.v1.global_variables_initializer())
        policy.load_variables(load_path=ckpt)
        existing = set(tf.compat.v1.global_variables())
        actor_vars = policy.get_trainable_variables()
        critic_vars = tf.compat.v1.get_collection(
            tf.compat.v1.GraphKeys.TRAINABLE_VARIABLES, "state_critic")
        actor_grads = tf.gradients(actor_loss, actor_vars)
        actor_pairs = [(grad, var) for grad, var in zip(actor_grads, actor_vars) if grad is not None]
        clipped_grads, actor_norm = tf.clip_by_global_norm(
            [grad for grad, _var in actor_pairs], 0.5)
        actor_opt = tf.compat.v1.train.AdamOptimizer(learning_rate=5e-4, epsilon=1e-5)
        with tf.compat.v1.variable_scope("ppo_update"):
            actor_op = actor_opt.apply_gradients(
                list(zip(clipped_grads, [var for _grad, var in actor_pairs])))
        critic_grads = tf.gradients(critic_loss, critic_vars)
        critic_pairs = [(grad, var) for grad, var in zip(critic_grads, critic_vars) if grad is not None]
        cclipped, _cn = tf.clip_by_global_norm([grad for grad, _var in critic_pairs], 10.0)
        critic_opt = tf.compat.v1.train.AdamOptimizer(learning_rate=1e-3, epsilon=1e-5)
        critic_op = critic_opt.apply_gradients(
            list(zip(cclipped, [var for _grad, var in critic_pairs])))
        fresh = [var for var in tf.compat.v1.global_variables() if var not in existing]
        sess.run(tf.compat.v1.variables_initializer(fresh))

        def pack(paths):
            observations = np.asarray([path["observations"] for path in paths], dtype=np.float32)
            actions = np.asarray([path["actions"] for path in paths], dtype=np.int32)
            logits = np.asarray([path["logits"] for path in paths], dtype=np.float32)
            rewards = np.asarray([path["rewards"] for path in paths], dtype=np.float64)
            return observations, actions, logits, rewards

        def feed(observations, actions, extra=None):
            data = {
                policy.obs: observations,
                policy.decoder_targets: actions,
                policy.decoder_inputs: _shift(actions),
                policy.decoder_full_length: np.full((actions.shape[0],), actions.shape[1], dtype=np.int32),
            }
            if extra:
                data.update(extra)
            return data

        def predict(observations, actions):
            return sess.run(value, feed_dict=feed(observations, actions))

        def decode():
            actions = sess.run(
                policy.network.greedy_decoder_prediction,
                feed_dict={policy.obs: obs0, policy.decoder_full_length: length0},
            )
            return np.asarray(actions, dtype=np.int32)

        probe = sampler.obtain_samples(log=False)
        probe = probe[:obs0.shape[0]]
        p_obs, p_act, p_log, _p_rew = pack(probe)
        forced = sess.run(new_logits, feed_dict=feed(p_obs, p_act))
        gap = float(np.max(np.abs(forced - p_log)))
        print("LOGIT_MATCH", gap, flush=True)
        if gap > 1e-2:
            raise RuntimeError("teacher forcing does not reproduce the sampled logits: %.6g" % gap)

        def one_batch():
            paths = sampler.obtain_samples(log=False)
            if len(paths) != 1000:
                raise RuntimeError("expected 1000 trajectories, got %d" % len(paths))
            observations, actions, logits, rewards = pack(paths)
            values = predict(observations, actions)
            returns = _returns(rewards, discount)
            advantages = _gae(rewards, values, discount, lam)
            flat = advantages.reshape(-1)
            advantages = (advantages - flat.mean()) / (flat.std() + 1e-8)
            return observations, actions, logits, returns, advantages

        def fit_critic(observations, actions, returns):
            train_obs = observations[:-holdout]
            train_act = actions[:-holdout]
            train_ret = returns[:-holdout]
            hold_obs = observations[-holdout:]
            hold_act = actions[-holdout:]
            hold_ret = returns[-holdout:]
            _unused, mae = sess.run(
                [critic_op, critic_mae],
                feed_dict=feed(train_obs, train_act, {returns_ph: train_ret.astype(np.float32)}),
            )
            hold_v = predict(hold_obs, hold_act)
            ev = explained_variance_1d(hold_v.reshape(-1), hold_ret.reshape(-1))
            return float(mae), float(ev)

        for step in range(warm):
            observations, actions, _logits, returns, _adv = one_batch()
            mae, ev = fit_critic(observations, actions, returns)
            print("CRITWARM %d mae %.4f ev %.4f" % (step, mae, ev), flush=True)

        for itr in range(n_itr):
            observations, actions, logits, returns, advantages = one_batch()
            mae, ev = fit_critic(observations, actions, returns)
            sess.run(
                actor_op,
                feed_dict=feed(observations, actions, {
                    old_logits: logits,
                    adv_ph: advantages.astype(np.float32),
                }),
            )
            chosen = decode()
            official = _score(env, chosen)
            mix = _mix(chosen)
            print(
                "CRITITR %d argmax %.4f greedy %.4f gap %+.4f ev %.4f mae %.4f mix %.3f %.3f %.3f"
                % (
                    itr, float(np.mean(official)), greedy_mean,
                    float(np.mean(official) - greedy_mean), ev, mae, mix[0], mix[1], mix[2],
                ),
                flush=True,
            )

        final = _score(env, decode())
        print(
            "CRITDONE argmax %.6f greedy %.6f gap %+.6f"
            % (float(np.mean(final)), greedy_mean, float(np.mean(final) - greedy_mean)),
            flush=True,
        )


if __name__ == "__main__":
    main()
