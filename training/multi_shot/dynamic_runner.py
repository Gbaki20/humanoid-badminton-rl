# Copyright (c) 2021-2025, ETH Zurich and NVIDIA CORPORATION
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

# Adapted from the installed RSL-RL learn loop. Only the iteration limit changes.
from pathlib import Path
from collections import deque
import os, time, torch
from rsl_rl.runners import OnPolicyRunner
from rsl_rl.utils import store_code_state

class DynamicRunner(OnPolicyRunner):
    def learn(self, num_learning_iterations: int, init_at_random_ep_len: bool = False) -> None:
        # Initialize writer
        self._prepare_logging_writer()

        # Randomize initial episode lengths (for exploration)
        if init_at_random_ep_len:
            self.env.episode_length_buf = torch.randint_like(
                self.env.episode_length_buf, high=int(self.env.max_episode_length)
            )

        # Start learning
        obs = self.env.get_observations().to(self.device)
        self.train_mode()  # switch to train mode (for dropout for example)

        # Book keeping
        ep_infos = []
        rewbuffer = deque(maxlen=100)
        lenbuffer = deque(maxlen=100)
        cur_reward_sum = torch.zeros(self.env.num_envs, dtype=torch.float, device=self.device)
        cur_episode_length = torch.zeros(self.env.num_envs, dtype=torch.float, device=self.device)

        # Create buffers for logging extrinsic and intrinsic rewards
        if self.alg.rnd:
            erewbuffer = deque(maxlen=100)
            irewbuffer = deque(maxlen=100)
            cur_ereward_sum = torch.zeros(self.env.num_envs, dtype=torch.float, device=self.device)
            cur_ireward_sum = torch.zeros(self.env.num_envs, dtype=torch.float, device=self.device)

        # Ensure all parameters are in-synced
        if self.is_distributed:
            print(f"Synchronizing parameters for rank {self.gpu_global_rank}...")
            self.alg.broadcast_parameters()

        # Start training
        start_iter = self.current_learning_iteration
        tot_iter = start_iter + num_learning_iterations
        if self.is_distributed:
            raise RuntimeError("Dynamic target is single-process only")
        target_file = Path(self.log_dir).parent / "target_iteration.txt"
        it = start_iter - 1
        last_error = None
        while True:
            try:
                target = int(target_file.read_text(encoding="utf-8-sig").strip())
                if target < start_iter:
                    raise ValueError("target precedes start")
            except (ValueError, OSError) as exc:
                if str(exc) != last_error:
                    print("TARGET_INVALID retaining", tot_iter-1, str(exc), flush=True)
                last_error = str(exc)
            else:
                if target != tot_iter-1 or it < start_iter or last_error:
                    print("TARGET_INCLUSIVE",target,"after",it,flush=True)
                last_error = None
                tot_iter = target + 1
                num_learning_iterations = tot_iter - start_iter
            if it + 1 >= tot_iter:
                print("DYNAMIC_FINISHED",it,flush=True)
                break
            it += 1
            start = time.time()
            # Rollout
            with torch.inference_mode():
                for _ in range(self.num_steps_per_env):
                    # Sample actions
                    actions = self.alg.act(obs)
                    # Step the environment
                    obs, rewards, dones, extras = self.env.step(actions.to(self.env.device))
                    # Move to device
                    obs, rewards, dones = (obs.to(self.device), rewards.to(self.device), dones.to(self.device))
                    # Process the step
                    self.alg.process_env_step(obs, rewards, dones, extras)
                    # Extract intrinsic rewards (only for logging)
                    intrinsic_rewards = self.alg.intrinsic_rewards if self.alg.rnd else None
                    # Book keeping
                    if self.log_dir is not None:
                        if "episode" in extras:
                            ep_infos.append(extras["episode"])
                        elif "log" in extras:
                            ep_infos.append(extras["log"])
                        # Update rewards
                        if self.alg.rnd:
                            cur_ereward_sum += rewards
                            cur_ireward_sum += intrinsic_rewards
                            cur_reward_sum += rewards + intrinsic_rewards
                        else:
                            cur_reward_sum += rewards
                        # Update episode length
                        cur_episode_length += 1
                        # Clear data for completed episodes
                        new_ids = (dones > 0).nonzero(as_tuple=False)
                        rewbuffer.extend(cur_reward_sum[new_ids][:, 0].cpu().numpy().tolist())
                        lenbuffer.extend(cur_episode_length[new_ids][:, 0].cpu().numpy().tolist())
                        cur_reward_sum[new_ids] = 0
                        cur_episode_length[new_ids] = 0
                        if self.alg.rnd:
                            erewbuffer.extend(cur_ereward_sum[new_ids][:, 0].cpu().numpy().tolist())
                            irewbuffer.extend(cur_ireward_sum[new_ids][:, 0].cpu().numpy().tolist())
                            cur_ereward_sum[new_ids] = 0
                            cur_ireward_sum[new_ids] = 0

                stop = time.time()
                collection_time = stop - start
                start = stop

                # Compute returns
                self.alg.compute_returns(obs)

            # Update policy
            loss_dict = self.alg.update()

            stop = time.time()
            learn_time = stop - start
            self.current_learning_iteration = it

            if self.log_dir is not None and not self.disable_logs:
                # Log information
                self.log(locals())
                # Save model
                if it % self.save_interval == 0 or it in (24893,25143,25393,25643):
                    self.save(os.path.join(self.log_dir, f"model_{it}.pt"))

            # Clear episode infos
            ep_infos.clear()
            # Save code state
            if it == start_iter and not self.disable_logs:
                # Obtain all the diff files
                git_file_paths = store_code_state(self.log_dir, self.git_status_repos)
                # If possible store them to wandb or neptune
                if self.logger_type in ["wandb", "neptune"] and git_file_paths:
                    for path in git_file_paths:
                        self.writer.save_file(path)

        # Save the final model after training
        if self.log_dir is not None and not self.disable_logs:
            self.save(os.path.join(self.log_dir, f"model_{self.current_learning_iteration}.pt"))


    def log(self, locs, *args, **kwargs):
        from distance_metrics import summarize
        infos=locs["ep_infos"]
        import drill
        drills=[info.pop("_drill_rows") for info in infos if "_drill_rows" in info]
        self.env.schedule.update(torch.cat(drills) if drills else None,locs["it"],self.writer,self.log_dir)
        if drills:
            for tag,val in drill.log_move(torch.cat(drills)):
                self.writer.add_scalar(tag,val,locs["it"])
        infos[:]=[x for x in infos if x]
        from opening import log_rows
        played=[info.pop("_opening_rows") for info in infos if "_opening_rows" in info]
        if played:
            for tag,val in log_rows(torch.cat(played)):
                self.writer.add_scalar(tag,val,locs["it"])
        from movement_stage import summary
        movement_rows=[info.pop("_movement_rows") for info in infos if "_movement_rows" in info]
        if movement_rows:
            for tag,val in summary(torch.cat(movement_rows)).items():
                self.writer.add_scalar(tag,val.item(),locs["it"])
        rows=[info.pop("_distance_rows") for info in infos if "_distance_rows" in info]
        if rows:
            # Aggregate by completed episode, including groups absent on the first step.
            for tag,val in summarize(torch.cat(rows)).items():
                self.writer.add_scalar(tag,val.item(),locs["it"])
        return super().log(locs,*args,**kwargs)
