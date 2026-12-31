"""One task-4 adaptation. Does not edit the PPO or policy source.

PPO_LAMBDA selects GAE lambda. PPO_ENTROPY adds a fixed entropy bonus.
The reported number is hard argmax makespan after the updates.
"""

import os

import numpy as np
import tensorflow as tf

from meta_algos.ppo_offloading import PPO


LAMBDA = float(os.environ.get("PPO_LAMBDA", "0.95"))
ENTROPY = float(os.environ.get("PPO_ENTROPY", "0"))
TAG = os.environ.get("PPO_TAG", "PPO")


class EntropyPPO(PPO):
    """Same update as PPO, plus a constant entropy bonus. Built in this file only."""

    def __init__(self, entropy_coef, **kwargs):
        self.entropy_coef = entropy_coef
        super(EntropyPPO, self).__init__(**kwargs)

    def build_graph(self):
        new_logits = self.policy.network.decoder_logits
        self.decoder_inputs = self.policy.decoder_inputs
        self.old_logits = tf.placeholder(dtype=tf.float32, shape=[None, None, self.policy.action_dim])
        self.actions = self.policy.decoder_targets
        self.obs = self.policy.obs
        self.vpred = self.policy.vf
        self.decoder_full_length = self.policy.decoder_full_length
        self.old_v = tf.placeholder(dtype=tf.float32, shape=[None, None])
        self.advs = tf.placeholder(dtype=tf.float32, shape=[None, None])
        self.r = tf.placeholder(dtype=tf.float32, shape=[None, None])

        with tf.compat.v1.variable_scope("ppo_update"):
            ratio = self.policy.distribution.likelihood_ratio_sym(self.actions, self.old_logits, new_logits)
            clipped = tf.minimum(
                ratio * self.advs,
                tf.clip_by_value(ratio, 1.0 - self.clip_value, 1.0 + self.clip_value) * self.advs,
            )
            self.surr_obj = -tf.reduce_mean(clipped)
            vpred_clip = self.vpred + tf.clip_by_value(self.vpred - self.old_v, -self.clip_value, self.clip_value)
            vf_1 = tf.square(self.vpred - self.r)
            vf_2 = tf.square(vpred_clip - self.r)
            self.vf_loss = 0.5 * tf.reduce_mean(tf.maximum(vf_1, vf_2))
            entropy = tf.reduce_mean(self.policy.network.entropy())
            self.total_loss = self.surr_obj + self.vf_coef * self.vf_loss - self.entropy_coef * entropy
            params = self.policy.network.get_trainable_variables()
            grads_and_vars = self.optimizer.compute_gradients(self.total_loss, params)
            grads, var = zip(*grads_and_vars)
            if self.max_grad_norm is not None:
                grads, _norm = tf.clip_by_global_norm(grads, self.max_grad_norm)
            self._train = self.optimizer.apply_gradients(list(zip(grads, var)))


def _score(env, actions):
    spans = []
    graphs = env.task_graphs_batchs[env.task_id]
    for graph, act in zip(graphs, actions):
        plan = [(int(task_id), int(a)) for a, task_id in zip(act, graph.prioritize_sequence)]
        _, span, _, _ = env.get_scheduling_cost_step_by_step(plan, graph)
        spans.append(float(span))
    return np.asarray(spans, dtype=np.float64)


def _mix(actions):
    flat = np.asarray(actions).reshape(-1)
    return [float(np.mean(flat == channel)) for channel in (0, 1, 2)]


def main():
    from env.mec_offloaing_envs.channel import IDLE_MEC_MBPS, IDLE_V2V_MBPS
    from env.mec_offloaing_envs.offloading_env import OffloadingEnvironment, Resources
    from policies.meta_seq2seq_policy import Seq2SeqPolicy
    from samplers.seq2seq_sampler import Seq2SeqSampler
    from samplers.seq2seq_sampler_process import Seq2SeSamplerProcessor
    from baselines.vf_baseline import ValueFunctionBaseline

    graph_path = os.environ.get(
        "MRLCO_EVAL_GRAPH",
        "./env/mec_offloaing_envs/data/meta_offloading_20/offload_random20_4/random.20.",
    )
    n_itr = int(os.environ.get("MRLCO_N_ITR", "100"))
    ckpt = os.environ.get("MRLCO_CKPT", "./meta_model_clocks/meta_model_1800.ckpt")
    print("TAG", TAG, "lambda", LAMBDA, "entropy", ENTROPY, flush=True)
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
    obs = np.asarray(env.encoder_batchs[0], dtype=np.float32)
    _plans, greedy_batch = env.greedy_solution()
    greedy_mean = float(np.mean(greedy_batch[0]))
    print("GREEDY", greedy_mean, flush=True)

    policy = Seq2SeqPolicy(
        obs_dim=int(obs.shape[-1]),
        encoder_units=128,
        decoder_units=128,
        vocab_size=3,
        name="core_policy",
    )
    sampler = Seq2SeqSampler(
        env, policy, rollouts_per_meta_task=1, max_path_length=20000, parallel=False,
    )
    processor = Seq2SeSamplerProcessor(
        baseline=ValueFunctionBaseline(),
        discount=0.99,
        gae_lambda=LAMBDA,
        normalize_adv=True,
        positive_adv=False,
    )
    if ENTROPY > 0.0:
        algo = EntropyPPO(
            entropy_coef=ENTROPY,
            policy=policy,
            meta_sampler=sampler,
            meta_sampler_process=processor,
            lr=5e-4,
            num_inner_grad_steps=1,
            clip_value=0.3,
            max_grad_norm=0.5,
        )
    else:
        algo = PPO(
            policy=policy,
            meta_sampler=sampler,
            meta_sampler_process=processor,
            lr=5e-4,
            num_inner_grad_steps=1,
            clip_value=0.3,
            max_grad_norm=0.5,
        )

    gpu_fraction = float(os.environ.get("GPU_MEM_FRACTION", "0.08"))
    tf_config = tf.compat.v1.ConfigProto()
    tf_config.gpu_options.allow_growth = True
    tf_config.gpu_options.per_process_gpu_memory_fraction = gpu_fraction
    length = np.full((obs.shape[0],), obs.shape[1], dtype=np.int32)

    with tf.compat.v1.Session(config=tf_config) as sess:
        sess.run(tf.compat.v1.global_variables_initializer())
        policy.load_variables(load_path=ckpt)

        def decode():
            actions = sess.run(
                policy.network.greedy_decoder_prediction,
                feed_dict={policy.obs: obs, policy.decoder_full_length: length},
            )
            return np.asarray(actions, dtype=np.int32)

        for itr in range(n_itr):
            paths = sampler.obtain_samples(log=False)
            samples = processor.process_samples(paths, log=False)
            algo.UpdatePPOTarget(samples, batch_size=1000)
            chosen = decode()
            official = _score(env, chosen)
            mix = _mix(chosen)
            print(
                "%sITR %d argmax %.4f greedy %.4f gap %+.4f mix %.3f %.3f %.3f"
                % (
                    TAG, itr, float(np.mean(official)), greedy_mean,
                    float(np.mean(official) - greedy_mean), mix[0], mix[1], mix[2],
                ),
                flush=True,
            )

        final = _score(env, decode())
        print(
            "%sDONE argmax %.6f greedy %.6f gap %+.6f"
            % (TAG, float(np.mean(final)), greedy_mean, float(np.mean(final) - greedy_mean)),
            flush=True,
        )


if __name__ == "__main__":
    main()
