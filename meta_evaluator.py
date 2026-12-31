import os
import tensorflow as tf
import numpy as np
import time
from utils import logger

class Trainer():
    def __init__(self,algo,
                env,
                sampler,
                sample_processor,
                policy,
                n_itr,
                batch_size=500,
                start_itr=0,
                num_inner_grad_steps=3):
        self.algo = algo
        self.env = env
        self.sampler = sampler
        self.sampler_processor = sample_processor
        self.policy = policy
        self.n_itr = n_itr
        self.start_itr = start_itr
        self.num_inner_grad_steps = num_inner_grad_steps
        self.batch_size = batch_size

    def train(self):
        """
        Implement the repilte algorithm for ppo reinforcement learning
        """
        start_time = time.time()
        avg_ret = []
        avg_pg_loss = []
        avg_vf_loss = []

        avg_latencies = []
        for itr in range(self.start_itr, self.n_itr):
            itr_start_time = time.time()
            logger.log("\n ---------------- Iteration %d ----------------" % itr)
            logger.log("Sampling set of tasks/goals for this meta-batch...")

            paths = self.sampler.obtain_samples(log=True, log_prefix='')

            """ ----------------- Processing Samples ---------------------"""
            logger.log("Processing samples...")
            samples_data = self.sampler_processor.process_samples(paths, log='all', log_prefix='')

            """ ------------------- Inner Policy Update --------------------"""
            policy_losses, value_losses = self.algo.UpdatePPOTarget(samples_data, batch_size=self.batch_size)

            print("average task losses: ", np.mean(policy_losses))
            avg_pg_loss.append(np.mean(policy_losses))

            print("average value losses: ", np.mean(value_losses))
            avg_vf_loss.append(np.mean(value_losses))

            print("Evaluate the one-step update for sub-task policy")
            new_paths = self.sampler.obtain_samples(log=True, log_prefix='')
            new_samples_data = self.sampler_processor.process_samples(new_paths, log=False, log_prefix='')
            values = np.concatenate([np.asarray(path["actions"]).reshape(-1) for path in new_paths])
            action_mix = [float(np.mean(values == action)) if values.size else 0.0 for action in (0, 1, 2)]
            print("action mix local/mec/v2v:", action_mix)

            """ ------------------- Logging Stuff --------------------------"""

            ret = np.sum(new_samples_data['rewards'], axis=-1)
            avg_reward = np.mean(ret)

            latency = new_samples_data['finish_time']
            avg_latency = np.mean(latency)

            avg_latencies.append(avg_latency)


            logger.logkv('Itr', itr)
            logger.logkv('Average reward, ', avg_reward)
            logger.logkv('Average latency,', avg_latency)
            logger.logkv('ActionLocal', action_mix[0])
            logger.logkv('ActionMEC', action_mix[1])
            logger.logkv('ActionV2V', action_mix[2])
            logger.dumpkvs()
            avg_ret.append(avg_reward)

        return avg_ret, avg_pg_loss,avg_vf_loss, avg_latencies

if __name__ == "__main__":
    from env.mec_offloaing_envs.channel import IDLE_MEC_MBPS, IDLE_V2V_MBPS
    from env.mec_offloaing_envs.offloading_env import Resources
    from env.mec_offloaing_envs.offloading_env import OffloadingEnvironment
    from policies.meta_seq2seq_policy import  Seq2SeqPolicy
    from samplers.seq2seq_sampler import Seq2SeqSampler
    from samplers.seq2seq_sampler_process import Seq2SeSamplerProcessor
    from baselines.vf_baseline import ValueFunctionBaseline
    from meta_algos.ppo_offloading import PPO
    from utils import utils, logger

    logger.configure(dir=os.environ.get("MRLCO_LOG_DIR", "./meta_evaluate_ppo_log/task12_match_trainer"),
                     format_strs=['stdout', 'log', 'csv'])

    resource_cluster = Resources(mec_process_capable=(5.0 * 1024 * 1024),
                                 mobile_process_capable=(1.0 * 1024 * 1024),
                                 bandwidth_up=IDLE_MEC_MBPS, bandwidth_dl=IDLE_MEC_MBPS,
                                 bandwidth_v2v=IDLE_V2V_MBPS,
                                 latency_weight=1.0, energy_weight=0.0,
                                 deadline_penalty_weight=0.0)

    graph_path = os.environ.get(
        "MRLCO_EVAL_GRAPH",
        "./env/mec_offloaing_envs/data/meta_offloading_20/offload_random20_12/random.20.",
    )
    print("eval graph", graph_path)
    env = OffloadingEnvironment(resource_cluster=resource_cluster,
                                batch_size=100,
                                graph_number=100,
                                graph_file_paths=[graph_path],
                                time_major=False)

    print("calculate baseline solution======")

    env.set_task(0)
    action, finish_time = env.greedy_solution()
    target_batch, task_finish_time_batch = env.get_reward_batch_step_by_step(action[env.task_id],
                                          env.task_graphs_batchs[env.task_id],
                                          env.max_running_time_batchs[env.task_id],
                                          env.min_running_time_batchs[env.task_id])
    discounted_reward = []
    for reward_path in target_batch:
        discounted_reward.append(utils.discount_cumsum(reward_path, 1.0)[0])

    print("avg greedy solution: ", np.mean(discounted_reward))
    print("avg greedy solution: ", np.mean(task_finish_time_batch))
    print("avg greedy solution: ", np.mean(finish_time))

    print()
    finish_time = env.get_all_mec_execute_time()
    print("avg all remote solution: ", np.mean(finish_time))
    print()
    finish_time = env.get_all_locally_execute_time()
    print("avg all local solution: ", np.mean(finish_time))

    policy = Seq2SeqPolicy(obs_dim=env.input_dim,
                           encoder_units=128,
                           decoder_units=128,
                           vocab_size=3,
                           name="core_policy")

    sampler = Seq2SeqSampler(env,
                             policy,
                             rollouts_per_meta_task=1,
                             max_path_length=20000,
                             envs_per_task=None,
                             parallel=False)

    baseline = ValueFunctionBaseline()

    sample_processor = Seq2SeSamplerProcessor(baseline=baseline,
                                              discount=0.99,
                                              gae_lambda=0.95,
                                              normalize_adv=True,
                                              positive_adv=False)
    algo = PPO(policy=policy,
               meta_sampler=sampler,
               meta_sampler_process=sample_processor,
               lr=5e-4,
               num_inner_grad_steps=1,
               clip_value=0.3,
               max_grad_norm=0.5)

    # One held-out task. Inner step matches meta_trainer: Adam 5e-4, clip 0.3, one step, batch 1000.
    trainer = Trainer(algo=algo,
                      env=env,
                      sampler=sampler,
                      sample_processor=sample_processor,
                      policy=policy,
                      n_itr=100,
                      start_itr=0,
                      batch_size=1000,
                      num_inner_grad_steps=1)

    gpu_fraction = float(os.environ.get("GPU_MEM_FRACTION", "0.08"))
    tf_config = tf.compat.v1.ConfigProto()
    tf_config.gpu_options.allow_growth = True
    tf_config.gpu_options.per_process_gpu_memory_fraction = gpu_fraction
    with tf.compat.v1.Session(config=tf_config) as sess:
        sess.run(tf.compat.v1.global_variables_initializer())
        ckpt_dir = os.environ.get("MRLCO_CKPT_DIR", "./meta_model_clocks")
        explicit = os.environ.get("MRLCO_CKPT", "").strip()
        if explicit:
            load_path = explicit
        else:
            best_n = -1
            load_path = None
            for name in os.listdir(ckpt_dir):
                if not (name.startswith("meta_model_") and name.endswith(".ckpt")):
                    continue
                stem = name[len("meta_model_"):-len(".ckpt")]
                if stem.isdigit() and int(stem) > best_n:
                    best_n = int(stem)
                    load_path = os.path.join(ckpt_dir, name)
            if load_path is None:
                raise RuntimeError("no numbered checkpoint in %s" % ckpt_dir)
        print("checkpoint", load_path)
        policy.load_variables(load_path=load_path)
        avg_ret, avg_pg_loss, avg_vf_loss, avg_latencies = trainer.train()


