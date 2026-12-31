from env.base import MetaEnv
from env.mec_offloaing_envs.channel import (
    IDLE_MEC_MBPS, IDLE_V2V_MBPS, P_V2I_W, P_V2V_W, draw_n_other, mec_mbps,
)
from env.mec_offloaing_envs.energy import local_joules, mec_joules, v2v_joules
from env.mec_offloaing_envs.offloading_task_graph import OffloadingTaskGraph
from env.mec_offloaing_envs.deadlines import stamp, deadline_penalty

from samplers.vectorized_env_executor import MetaIterativeEnvExecutor
import numpy as np
import os

class Resources(object):
    """
    This class denotes the MEC server and Mobile devices (computation resources)

    Args:
        mec_process_capable: computation capacity of the MEC server
        mobile_process_capable: computation capacity of the mobile device
        bandwidth_up: wireless uplink band width
        bandwidth_dl: wireless downlink band width
    """

    def __init__(self, mec_process_capable,
                  mobile_process_capable, bandwidth_up = IDLE_MEC_MBPS, bandwidth_dl = IDLE_MEC_MBPS,
                  bandwidth_v2v = IDLE_V2V_MBPS, v2v_process_capable = None,
                  latency_weight = 0.8, energy_weight = 0.2,
                  deadline_penalty_weight = 1.0,
                  ptx = P_V2I_W, ptx_v2v = P_V2V_W):
        self.mec_process_capble = mec_process_capable
        self.mec_process_capable = mec_process_capable
        self.mobile_process_capable = mobile_process_capable
        self.v2v_process_capable = mobile_process_capable if v2v_process_capable is None else v2v_process_capable
        self.mobile_process_avaliable_time = 0.0
        self.mec_process_avaliable_time = 0.0

        self.bandwidth_up = bandwidth_up
        self.bandwidth_dl = bandwidth_dl
        self.bandwidth_v2v = bandwidth_v2v
        self.latency_weight = latency_weight
        self.energy_weight = energy_weight
        self.deadline_penalty_weight = deadline_penalty_weight
        self.ptx = ptx
        self.ptx_v2v = ptx_v2v

    def up_transmission_cost(self, data):
        rate = self.bandwidth_up * (1024.0 * 1024.0 / 8.0)

        transmission_time = data / rate

        return transmission_time

    def reset(self):
        self.mec_process_avaliable_time = 0.0
        self.mobile_process_avaliable_time = 0.0

    def dl_transmission_cost(self, data):
        rate = self.bandwidth_dl * (1024.0 * 1024.0 / 8.0)
        transmission_time = data / rate

        return transmission_time

    def v2v_transmission_cost(self, data):
        rate = self.bandwidth_v2v * (1024.0 * 1024.0 / 8.0)
        return data / rate

    def v2v_execution_cost(self, data):
        return self._computation_cost(data, self.v2v_process_capable)

    def locally_execution_cost(self, data):
        return self._computation_cost(data, self.mobile_process_capable)

    def mec_execution_cost(self, data):
        return self._computation_cost(data, self.mec_process_capble)

    def _computation_cost(self, data, processing_power):
        computation_time = data / processing_power

        return computation_time

class OffloadingEnvironment(MetaEnv):
    def __init__(self, resource_cluster, batch_size,
                 graph_number,
                 graph_file_paths, time_major, interferer_rng=None):
        self.resource_cluster = resource_cluster
        self._interferer_rng = interferer_rng if interferer_rng is not None else np.random.RandomState()
        self.task_graphs_batchs = []
        self.encoder_batchs = []
        self.encoder_lengths = []
        self.decoder_full_lengths = []
        self.max_running_time_batchs = []
        self.min_running_time_batchs = []
        self.graph_file_paths = graph_file_paths

        # load all the task graphs into the evnironment
        for graph_file_path in graph_file_paths:
            encoder_batchs, encoder_lengths, task_graph_batchs, decoder_full_lengths, max_running_time_batchs, min_running_time_batchs = \
                self.generate_point_batch_for_random_graphs(batch_size, graph_number, graph_file_path, time_major)

            self.encoder_batchs += encoder_batchs
            self.encoder_lengths += encoder_lengths
            self.task_graphs_batchs += task_graph_batchs
            self.decoder_full_lengths += decoder_full_lengths
            self.max_running_time_batchs += max_running_time_batchs
            self.min_running_time_batchs += min_running_time_batchs

        self.total_task = len(self.encoder_batchs)
        self.optimal_solution = -1
        self.task_id = -1
        self.time_major = time_major
        self.input_dim = np.array(encoder_batchs[0]).shape[-1]

        # set the file paht of task graphs.
        self.graph_file_paths = graph_file_paths
        self.graph_number = graph_number


        self.local_exe_time = self.get_all_locally_execute_time()
        self.mec_exe_time = self.get_all_mec_execute_time()

    def sample_tasks(self, n_tasks):
        """
        Samples task of the meta-environment

        Args:
            n_tasks (int) : number of different meta-tasks needed

        Returns:
            tasks (list) : an (n_tasks) length list of tasks
        """
        return np.random.choice(np.arange(self.total_task), n_tasks, replace=False)

    def merge_graphs(self):
        encoder_batchs = []
        encoder_lengths = []
        task_graphs_batchs = []
        decoder_full_lengths =[]
        max_running_time_batchs = []
        min_running_time_batchs = []

        for encoder_batch, encoder_length, task_graphs_batch, \
            decoder_full_length, max_running_time_batch, \
            min_running_time_batch in zip(self.encoder_batchs, self.encoder_lengths,
                                          self.task_graphs_batchs, self.decoder_full_lengths,
                                          self.max_running_time_batchs, self.min_running_time_batchs):
            encoder_batchs += encoder_batch.tolist()
            encoder_lengths += encoder_length.tolist()
            task_graphs_batchs += task_graphs_batch
            decoder_full_lengths += decoder_full_length.tolist()
            max_running_time_batchs += max_running_time_batch
            min_running_time_batchs += min_running_time_batch

        self.encoder_batchs = np.array([encoder_batchs])
        self.encoder_lengths = np.array([encoder_lengths])
        self.task_graphs_batchs = [task_graphs_batchs]
        self.decoder_full_lengths = np.array([decoder_full_lengths])
        self.max_running_time_batchs = np.array([max_running_time_batchs])
        self.min_running_time_batchs = np.array([min_running_time_batchs])

    def set_task(self, task):
        """
        Sets the specified task to the current environment

        Args:
            task: task of the meta-learning environment
        """
        self.task_id = task

    def get_task(self):
        """
        Gets the task that the agent is performing in the current environment

        Returns:
            task: task of the meta-learning environment
        """
        return self.graph_file_paths[self.task_id]

    def step(self, action):
        """Run one timestep of the environment's dynamics. When end of
        episode is reached, you are responsible for calling `reset()`
        to reset this environment's state.

        Accepts an action and returns a tuple (observation, reward, done, info).

        Args:
            action (object): an action provided by the agent

        Returns:
            observation (object): agent's observation of the current environment
            reward (float) : amount of reward returned after previous action
            done (bool): whether the episode has ended, in which case further step() calls will return undefined results
            info (dict): contains auxiliary diagnostic information (helpful for debugging, and sometimes learning)
        """
        plan_batch = []
        task_graph_batch = self.task_graphs_batchs[self.task_id]
        max_running_time_batch = self.max_running_time_batchs[self.task_id]
        min_running_time_batch = self.min_running_time_batchs[self.task_id]

        for action_sequence, task_graph in zip(action, task_graph_batch):
            plan_sequence = []

            for action, task_id in zip(action_sequence, task_graph.prioritize_sequence):
                plan_sequence.append((task_id, action))

            plan_batch.append(plan_sequence)

        reward_batch, task_finish_time= self.get_reward_batch_step_by_step(plan_batch,
                                                  task_graph_batch,
                                                  max_running_time_batch,
                                                  min_running_time_batch)

        done = True
        observation = np.array(self.encoder_batchs[self.task_id])
        info = task_finish_time

        return observation, reward_batch, done, info

    def reset(self):
        """Resets the state of the environment and returns an initial observation.

        Returns:
            observation (object): the initial observation.
        """
        # reset the resource environment.
        self.resource_cluster.reset()

        return np.array(self.encoder_batchs[self.task_id])

    def render(self, mode='human'):
        pass

    def generate_point_batch_for_random_graphs(self, batch_size, graph_number, graph_file_path, time_major):
        encoder_list = []
        task_graph_list = []

        encoder_batchs = []
        encoder_lengths = []
        task_graph_batchs = []
        decoder_full_lengths = []

        max_running_time_vector = []
        min_running_time_vector = []

        max_running_time_batchs = []
        min_running_time_batchs = []

        for i in range(graph_number):
            task_graph = OffloadingTaskGraph(graph_file_path + str(i) + '.gv')
            self._bind_mec_interferers(task_graph, draw_n_other(self._interferer_rng))
            stamp(task_graph, self.resource_cluster)
            task_graph_list.append(task_graph)

            max_time, min_time = self.calculate_max_min_runningcost(task_graph.max_data_size,
                                                                    task_graph.min_data_size)
            max_running_time_vector.append(max_time)
            min_running_time_vector.append(min_time)

            # the scheduling sequence will also store in self.'prioritize_sequence'
            scheduling_sequence = task_graph.prioritize_tasks(self.resource_cluster)

            task_encode = np.array(task_graph.encode_point_sequence_with_ranking_and_cost(scheduling_sequence,
                                                                                          self.resource_cluster), dtype=np.float32)
            self._set_energy_bounds(task_graph, scheduling_sequence)
            encoder_list.append(task_encode)

        for i in range(int(graph_number / batch_size)):
            start_batch_index = i * batch_size
            end_batch_index = (i + 1) * batch_size

            task_encode_batch = encoder_list[start_batch_index:end_batch_index]
            if time_major:
                task_encode_batch = np.array(task_encode_batch).swapaxes(0, 1)
                sequence_length = np.asarray([task_encode_batch.shape[0]] * task_encode_batch.shape[1])
            else:
                task_encode_batch = np.array(task_encode_batch)
                sequence_length = np.asarray([task_encode_batch.shape[1]] * task_encode_batch.shape[0])

            decoder_full_lengths.append(sequence_length)
            encoder_lengths.append(sequence_length)
            encoder_batchs.append(task_encode_batch)

            task_graph_batch = task_graph_list[start_batch_index:end_batch_index]
            task_graph_batchs.append(task_graph_batch)
            max_running_time_batchs.append(max_running_time_vector[start_batch_index:end_batch_index])
            min_running_time_batchs.append(min_running_time_vector[start_batch_index:end_batch_index])

        return encoder_batchs, encoder_lengths, task_graph_batchs, \
               decoder_full_lengths, max_running_time_batchs, \
               min_running_time_batchs

    def calculate_max_min_runningcost(self, max_data_size, min_data_size):
        max_time = max( [self.resource_cluster.up_transmission_cost(max_data_size),
                         self.resource_cluster.dl_transmission_cost(max_data_size),
                         self.resource_cluster.locally_execution_cost(max_data_size)] )

        min_time = self.resource_cluster.mec_execution_cost(min_data_size)

        return max_time, min_time

    def _set_energy_bounds(self, task_graph, order):
        totals = []
        for action in (0, 1, 2):
            plan = [(task_id, action) for task_id in order]
            _, _, step_energy, _ = self.get_scheduling_cost_step_by_step(plan, task_graph)
            totals.append(float(np.sum(step_energy)))
        task_graph.energy_min = min(totals)
        task_graph.energy_max = max(totals)

    def _bind_mec_interferers(self, task_graph, n_other):
        """One N for the whole graph. V2V bandwidth stays the empty-channel rate."""
        task_graph.n_mec = int(n_other)
        task_graph.mec_mbps = float(mec_mbps(task_graph.n_mec))
        self._use_graph_channel(task_graph)

    def _use_graph_channel(self, task_graph):
        n_other = int(getattr(task_graph, "n_mec", 0))
        mbps = getattr(task_graph, "mec_mbps", None)
        if mbps is None:
            mbps = float(mec_mbps(n_other))
            task_graph.n_mec = n_other
            task_graph.mec_mbps = mbps
        self.resource_cluster.bandwidth_up = float(mbps)
        self.resource_cluster.bandwidth_dl = float(mbps)
        self.resource_cluster.bandwidth_v2v = IDLE_V2V_MBPS

    def get_scheduling_cost_step_by_step(self, plan, task_graph):
        self._use_graph_channel(task_graph)
        cloud_avaliable_time = 0.0
        ws_avaliable_time = 0.0
        wr_avaliable_time = 0.0
        local_avaliable_time = 0.0
        v2v_ul_avaliable_time = 0.0
        v2v_cpu_avaliable_time = 0.0
        v2v_dl_avaliable_time = 0.0

        T_l = [0] * task_graph.task_number
        T_ul = [0] * task_graph.task_number
        T_dl = [0] * task_graph.task_number

        FT_cloud = [0] * task_graph.task_number
        FT_ws = [0] * task_graph.task_number
        FT_locally = [0] * task_graph.task_number
        FT_wr = [0] * task_graph.task_number
        FT_v2v_ul = [0] * task_graph.task_number
        FT_v2v_cpu = [0] * task_graph.task_number
        FT_v2v_dl = [0] * task_graph.task_number
        current_FT = 0.0
        return_latency = []
        return_energy = []
        return_ready = []

        for item in plan:
            i = item[0]
            task = task_graph.task_list[i]
            x = item[1]
            preds = task_graph.pre_task_sets[i]
            energy = 0.0

            if x == 0:
                if len(preds) != 0:
                    start_time = max(local_avaliable_time,
                                     max([max(FT_locally[j], FT_wr[j], FT_v2v_dl[j]) for j in preds]))
                else:
                    start_time = local_avaliable_time

                T_l[i] = self.resource_cluster.locally_execution_cost(task.processing_data_size)
                FT_locally[i] = start_time + T_l[i]
                local_avaliable_time = FT_locally[i]
                task_finish_time = FT_locally[i]
                energy = local_joules(task.processing_data_size)
            elif x == 2:
                pred_ready = 0.0 if len(preds) == 0 else max(
                    max(FT_locally[j], FT_wr[j], FT_v2v_dl[j]) for j in preds)
                t_ul = self.resource_cluster.v2v_transmission_cost(task.processing_data_size)
                FT_v2v_ul[i] = max(v2v_ul_avaliable_time, pred_ready) + t_ul
                v2v_ul_avaliable_time = FT_v2v_ul[i]

                helper_pred = 0.0 if len(preds) == 0 else max(FT_v2v_cpu[j] for j in preds)
                t_exec = self.resource_cluster.v2v_execution_cost(task.processing_data_size)
                FT_v2v_cpu[i] = max(v2v_cpu_avaliable_time, FT_v2v_ul[i], helper_pred) + t_exec
                v2v_cpu_avaliable_time = FT_v2v_cpu[i]

                t_dl = self.resource_cluster.v2v_transmission_cost(task.transmission_data_size)
                FT_v2v_dl[i] = max(v2v_dl_avaliable_time, FT_v2v_cpu[i]) + t_dl
                v2v_dl_avaliable_time = FT_v2v_dl[i]
                task_finish_time = FT_v2v_dl[i]
                energy = v2v_joules(task.processing_data_size, t_ul, t_dl)
            else:
                if len(preds) != 0:
                    ws_start_time = max(ws_avaliable_time,
                                        max([max(FT_locally[j], FT_ws[j], FT_v2v_dl[j]) for j in preds]))

                    T_ul[i] = self.resource_cluster.up_transmission_cost(task.processing_data_size)
                    ws_finish_time = ws_start_time + T_ul[i]
                    FT_ws[i] = ws_finish_time
                    ws_avaliable_time = ws_finish_time

                    cloud_start_time = max(cloud_avaliable_time,
                                           max([max(FT_ws[i], FT_cloud[j]) for j in preds]))
                    cloud_finish_time = cloud_start_time + self.resource_cluster.mec_execution_cost(task.processing_data_size)
                    FT_cloud[i] = cloud_finish_time
                    cloud_avaliable_time = cloud_finish_time

                    wr_start_time = max(wr_avaliable_time, FT_cloud[i])
                    T_dl[i] = self.resource_cluster.dl_transmission_cost(task.transmission_data_size)
                    wr_finish_time = wr_start_time + T_dl[i]
                    FT_wr[i] = wr_finish_time
                    wr_avaliable_time = wr_finish_time
                else:
                    ws_start_time = ws_avaliable_time
                    T_ul[i] = self.resource_cluster.up_transmission_cost(task.processing_data_size)
                    ws_finish_time = ws_start_time + T_ul[i]
                    FT_ws[i] = ws_finish_time
                    ws_avaliable_time = ws_finish_time

                    cloud_start_time = max(cloud_avaliable_time, FT_ws[i])
                    cloud_finish_time = cloud_start_time + self.resource_cluster.mec_execution_cost(task.processing_data_size)
                    FT_cloud[i] = cloud_finish_time
                    cloud_avaliable_time = cloud_finish_time

                    wr_start_time = max(wr_avaliable_time, FT_cloud[i])
                    T_dl[i] = self.resource_cluster.dl_transmission_cost(task.transmission_data_size)
                    wr_finish_time = wr_start_time + T_dl[i]
                    FT_wr[i] = wr_finish_time
                    wr_avaliable_time = wr_finish_time

                task_finish_time = wr_finish_time
                energy = mec_joules(T_ul[i], T_dl[i])

            delta_make_span = max(task_finish_time, current_FT) - current_FT
            current_FT = max(task_finish_time, current_FT)
            return_latency.append(delta_make_span)
            return_energy.append(energy)
            return_ready.append(task_finish_time)

        return return_latency, current_FT, return_energy, return_ready

    def score_func(self, cost, max_time, min_time):
        return -(cost - min_time) / (max_time - min_time)

    def get_reward_batch_step_by_step(self, action_sequence_batch, task_graph_batch,
                                      max_running_time_batch, min_running_time_batch):
        target_batch = []
        task_finish_time_batch = []
        for i in range(len(action_sequence_batch)):
            max_running_time = max_running_time_batch[i]
            min_running_time = min_running_time_batch[i]

            task_graph = task_graph_batch[i]
            self.resource_cluster.reset()
            plan = action_sequence_batch[i]
            cost, task_finish_time, step_energy, ready_times = self.get_scheduling_cost_step_by_step(plan, task_graph)

            latency = self.score_func(np.asarray(cost, dtype=np.float64), max_running_time, min_running_time)
            energy_total = float(np.sum(step_energy))
            energy_span = max(float(task_graph.energy_max) - float(task_graph.energy_min), 1e-8)
            energy_score = -(energy_total - float(task_graph.energy_min)) / energy_span
            energy_each = energy_score / float(len(plan))
            penalties = [
                deadline_penalty(task_graph.task_list[task_id], ready)
                for (task_id, _), ready in zip(plan, ready_times)
            ]
            score = (self.resource_cluster.latency_weight * np.asarray(latency)
                     + self.resource_cluster.energy_weight * energy_each
                     - self.resource_cluster.deadline_penalty_weight * np.asarray(penalties, dtype=np.float64))
            target_batch.append(score)
            task_finish_time_batch.append(task_finish_time)

        target_batch = np.array(target_batch)
        return target_batch, task_finish_time_batch

    def _heft_order(self, task_graph):
        """Upward rank with the fastest of local, MEC, and V2V.

        Does not replace `prioritize_sequence`. Training still ranks with
        min(local, MEC) only.
        """
        cluster = self.resource_cluster
        weight = [0.0] * task_graph.task_number
        for i, task in enumerate(task_graph.task_list):
            local = cluster.locally_execution_cost(task.processing_data_size)
            mec = (cluster.up_transmission_cost(task.processing_data_size)
                   + cluster.mec_execution_cost(task.processing_data_size)
                   + cluster.dl_transmission_cost(task.transmission_data_size))
            v2v = (cluster.v2v_transmission_cost(task.processing_data_size)
                   + cluster.v2v_execution_cost(task.processing_data_size)
                   + cluster.v2v_transmission_cost(task.transmission_data_size))
            weight[i] = min(local, mec, v2v)

        rank_dict = [-1.0] * task_graph.task_number

        def rank(task_index):
            if rank_dict[task_index] != -1.0:
                return rank_dict[task_index]
            succs = task_graph.succ_task_sets[task_index]
            if len(succs) == 0:
                rank_dict[task_index] = weight[task_index]
            else:
                rank_dict[task_index] = weight[task_index] + max(rank(j) for j in succs)
            return rank_dict[task_index]

        for i in range(task_graph.task_number):
            rank(i)
        return [int(i) for i in np.argsort(rank_dict)[::-1]]

    def _earliest_of_three(self, task_graph, order):
        """One pass. Each task takes the channel that finishes first.

        Queues match `get_scheduling_cost_step_by_step`. A rejected channel
        does not move its clock. Equal finish times keep MEC, then local.
        """
        self._use_graph_channel(task_graph)
        cluster = self.resource_cluster
        n = task_graph.task_number
        local_free = ws_free = cloud_free = wr_free = 0.0
        v2v_ul_free = v2v_cpu_free = v2v_dl_free = 0.0
        ft_local = [0.0] * n
        ft_ws = [0.0] * n
        ft_cloud = [0.0] * n
        ft_wr = [0.0] * n
        ft_v2v_ul = [0.0] * n
        ft_v2v_cpu = [0.0] * n
        ft_v2v_dl = [0.0] * n
        plan = []

        for i in order:
            task = task_graph.task_list[i]
            preds = task_graph.pre_task_sets[i]
            if len(preds) == 0:
                full = 0.0
                mec_data = 0.0
                parent_cloud = 0.0
                parent_vcpu = 0.0
            else:
                full = max(max(ft_local[j], ft_wr[j], ft_v2v_dl[j]) for j in preds)
                mec_data = max(max(ft_local[j], ft_ws[j], ft_v2v_dl[j]) for j in preds)
                parent_cloud = max(ft_cloud[j] for j in preds)
                parent_vcpu = max(ft_v2v_cpu[j] for j in preds)

            local_ft = max(local_free, full) + cluster.locally_execution_cost(task.processing_data_size)

            ws_ft = max(ws_free, mec_data) + cluster.up_transmission_cost(task.processing_data_size)
            cloud_ft = max(cloud_free, ws_ft, parent_cloud) + cluster.mec_execution_cost(task.processing_data_size)
            wr_ft = max(wr_free, cloud_ft) + cluster.dl_transmission_cost(task.transmission_data_size)

            vul_ft = max(v2v_ul_free, full) + cluster.v2v_transmission_cost(task.processing_data_size)
            vcpu_ft = max(v2v_cpu_free, vul_ft, parent_vcpu) + cluster.v2v_execution_cost(task.processing_data_size)
            vdl_ft = max(v2v_dl_free, vcpu_ft) + cluster.v2v_transmission_cost(task.transmission_data_size)

            action = 1
            chosen = wr_ft
            if local_ft < chosen:
                action = 0
                chosen = local_ft
            if vdl_ft < chosen:
                action = 2

            ft_local[i] = ft_ws[i] = ft_cloud[i] = ft_wr[i] = 0.0
            ft_v2v_ul[i] = ft_v2v_cpu[i] = ft_v2v_dl[i] = 0.0
            if action == 0:
                ft_local[i] = local_ft
                local_free = local_ft
            elif action == 2:
                ft_v2v_ul[i] = vul_ft
                ft_v2v_cpu[i] = vcpu_ft
                ft_v2v_dl[i] = vdl_ft
                v2v_ul_free = vul_ft
                v2v_cpu_free = vcpu_ft
                v2v_dl_free = vdl_ft
            else:
                ft_ws[i] = ws_ft
                ft_cloud[i] = cloud_ft
                ft_wr[i] = wr_ft
                ws_free = ws_ft
                cloud_free = cloud_ft
                wr_free = wr_ft
            plan.append((i, action))

        finish_time = max(max(ft_wr), max(ft_local), max(ft_v2v_dl))
        return plan, finish_time

    def greedy_solution(self):
        """Earliest of local, MEC, and V2V, in the training rank order."""
        result_plan = []
        finish_time_batchs = []
        for task_graph_batch in self.task_graphs_batchs:
            plan_batchs = []
            finish_time_plan = []
            for task_graph in task_graph_batch:
                plan, finish_time = self._earliest_of_three(task_graph, task_graph.prioritize_sequence)
                plan_batchs.append(plan)
                finish_time_plan.append(finish_time)
            finish_time_batchs.append(finish_time_plan)
            result_plan.append(plan_batchs)
        return result_plan, finish_time_batchs

    def heft_solution(self):
        """Same three-channel choice, ordered by the HEFT rank that includes V2V."""
        result_plan = []
        finish_time_batchs = []
        for task_graph_batch in self.task_graphs_batchs:
            plan_batchs = []
            finish_time_plan = []
            for task_graph in task_graph_batch:
                self._use_graph_channel(task_graph)
                order = self._heft_order(task_graph)
                plan, finish_time = self._earliest_of_three(task_graph, order)
                plan_batchs.append(plan)
                finish_time_plan.append(finish_time)
            finish_time_batchs.append(finish_time_plan)
            result_plan.append(plan_batchs)
        return result_plan, finish_time_batchs

    def calculate_optimal_solution(self):
        # Finding the optimal solution via exhausting search the solution space.
        def exhaustion_plans(n):
            plan_batch = []

            for i in range(2**n):
                plan_str = bin(i)
                plan = []

                for x in plan_str[2:]:
                    plan.append(int(x))

                while len(plan) < n:
                    plan.insert(0, 0)
                plan_batch.append(plan)
            return plan_batch

        n = self.task_graphs_batchs[0][0].task_number
        plan_batch = exhaustion_plans(n)

        print("exhausted plan size: ", len(plan_batch))

        task_graph_optimal_costs = []
        optimal_plan = []

        for task_graph_batch in self.task_graphs_batchs:
            task_graph_batch_cost = []
            for task_graph in task_graph_batch:
                plans_costs = []
                prioritize_plan = []

                for plan in plan_batch:
                    plan_sequence = []
                    for action, task_id in zip(plan, task_graph.prioritize_sequence):
                        plan_sequence.append((task_id, action))

                    cos, task_finish_time, _, _ = self.get_scheduling_cost_step_by_step(plan_sequence, task_graph)
                    plans_costs.append(task_finish_time)

                    prioritize_plan.append(plan_sequence)

                graph_min_cost = min(plans_costs)

                optimal_plan.append(prioritize_plan[np.argmin(plans_costs)])

                task_graph_batch_cost.append(graph_min_cost)

            print("task_graph_batch cost shape is {}".format(np.array(task_graph_batch_cost).shape))
            avg_minimal_cost = np.mean(task_graph_batch_cost)

            task_graph_optimal_costs.append(avg_minimal_cost)

        self.optimal_solution = task_graph_optimal_costs
        return task_graph_optimal_costs, optimal_plan

    def get_running_cost(self, action_sequence_batch, task_graph_batch):
        cost_batch = []
        energy_batch = []
        for action_sequence, task_graph in zip(action_sequence_batch,
                                               task_graph_batch):
            plan_sequence = []

            for action, task_id in zip(action_sequence,
                                       task_graph.prioritize_sequence):
                plan_sequence.append((task_id, action))

                _, task_finish_time, _, _ = self.get_scheduling_cost_step_by_step(plan_sequence, task_graph)

            cost_batch.append(task_finish_time)

        return cost_batch

    def get_all_locally_execute_time(self):
        running_cost = []
        for task_graph_batch, encode_batch in zip(self.task_graphs_batchs, self.encoder_batchs):
            batch_size = encode_batch.shape[0]
            sequence_length = encode_batch.shape[1]

            scheduling_action = np.zeros(shape=(batch_size, sequence_length), dtype=np.int32)
            running_cost_batch = self.get_running_cost(scheduling_action, task_graph_batch)
            running_cost.append(np.mean(running_cost_batch))

        return running_cost

    def get_all_mec_execute_time(self):
        running_cost = []

        for task_graph_batch, encode_batch in zip(self.task_graphs_batchs, self.encoder_batchs):
            batch_size = encode_batch.shape[0]
            sequence_length = encode_batch.shape[1]

            scheduling_action = np.ones(shape=(batch_size, sequence_length), dtype=np.int32)
            running_cost_batch = self.get_running_cost(scheduling_action, task_graph_batch)

            running_cost.append(np.mean(running_cost_batch))

        return running_cost

    def greedy_solution_for_current_task(self):
        result_plan, finish_time_batchs = self.greedy_solution()

        return result_plan[self.task_id], finish_time_batchs[self.task_id]



