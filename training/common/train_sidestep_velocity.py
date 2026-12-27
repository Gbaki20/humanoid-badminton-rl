"""Train a fresh no-ball leg policy on the 8330 observation layout."""

import torch
from isaaclab.utils.math import quat_apply, quat_apply_inverse
from rsl_rl.runners import OnPolicyRunner
from tensordict import TensorDict

from player_cfg import ANCHOR_HEIGHT, IDLE_CLOCK, reference_data
from train_serve20 import RslRlOnPolicyRunnerCfg, RslRlPpoActorCriticCfg, RslRlPpoAlgorithmCfg


def contact_step_potentials(support, swing, height, unloaded):
    """Bound the one-time credit for weight transfer and a supported foot lift."""
    transfer = ((support - swing - .15) / .60).clamp(0., 1.)
    lift = ((height - .01) / .04).clamp(0., 1.) * unloaded * (support >= .45)
    return torch.stack((transfer, lift), dim=1)


class StagedStep:
    """One unloaded, lifted and re-planted foot, followed by a quiet double stance."""

    reward_names = ("unload_progress", "lift_progress", "landing_progress", "phase_bonus", "settle")

    def __init__(self, stand, lift_height=.032, reentry=False):
        self.phase = torch.zeros_like(stand.episode_length_buf)
        self.highest_phase = self.phase.clone()
        self.reentries = self.phase.clone()
        self.reloaded_steps = self.phase.clone()
        self.confirm = torch.zeros_like(self.phase)
        self.peak = stand.zeros(3)
        self.origin = stand.zeros(3)
        self.initialized = self.phase.bool()
        self.air_target = self.phase.bool()
        self.landing_candidate = self.phase.bool()
        self.lift_height = lift_height
        self.reentry = reentry
        if not 0. < lift_height <= .10:
            raise ValueError("Lift height must be in (0, .10] m")

    def reset(self, ids):
        self.phase[ids] = 0
        self.highest_phase[ids] = 0
        self.reentries[ids] = 0
        self.reloaded_steps[ids] = 0
        self.confirm[ids] = 0
        self.peak[ids] = 0.
        self.initialized[ids] = False
        self.air_target[ids] = False
        self.landing_candidate[ids] = False

    def step(self, feet, contact, load, direction, distance, speed, tilt, failed, dt):
        side = (direction < 0.).long()
        idx = torch.arange(len(side), device=side.device)
        foot = feet[idx, side]
        moving_load, supporting_load = load[idx, side], load[idx, 1 - side]
        moving_contact, supporting_contact = contact[idx, side], contact[idx, 1 - side]
        self.origin.copy_(torch.where(self.initialized[:, None], self.origin, foot))
        self.initialized |= contact.any(1)
        delta = foot - self.origin
        height = delta[:, 2]
        travel = delta[:, 1] * direction
        landing_error = (delta[:, 0].square() + (travel - distance).square()).sqrt()
        support_quality = (supporting_load / .55).clamp(0., 1.)
        lift_supported = supporting_contact & (supporting_load >= .35) & (moving_load <= .32)
        unload = ((supporting_load - moving_load + .10) / .80).clamp(0., 1.)
        scale = self.lift_height if self.reentry else .04
        lift = (height / scale).clamp(0., 1.) * support_quality
        approach = (1. - landing_error / distance).clamp(0., 1.)
        landing = .75 * approach + .25 * approach * (1. - height / .04).clamp(0., 1.)
        potential = torch.stack((unload, lift, landing), dim=1)
        live = self.initialized & ~failed
        reload = torch.zeros_like(lift)
        if self.reentry:
            lift *= lift_supported
            potential[:, 1] = lift
            lost_support = live & (self.phase == 1) & ~lift_supported
            self.reloaded_steps.copy_(torch.where(lost_support, self.reloaded_steps + 1, 0))
            regress = self.reloaded_steps >= 3
            self.reentries += regress
            self.phase[regress] = 0
            self.confirm[regress] = 0
            self.reloaded_steps[regress] = 0
            load_error = (moving_load - .20).clamp_min(0.) + (.50 - supporting_load).clamp_min(0.)
            reload = -1.5 * dt * load_error.clamp_max(1.) * lost_support
        progress = ((potential - self.peak).clamp_min(0.) * live[:, None]
                    * (self.phase[:, None] == torch.arange(3, device=side.device)))
        self.peak += progress
        self.landing_candidate.copy_(moving_contact & (self.landing_candidate | self.air_target))
        self.air_target.copy_(~moving_contact & (self.air_target | ((self.phase == 2) & (travel >= .06)
                                                                 & (height >= .01) & (landing_error <= .04))))
        criteria = ((self.phase == 0) & supporting_contact & (supporting_load >= .50) & (moving_load <= .20)
                    | (self.phase == 1) & supporting_contact & ~moving_contact & (height >= self.lift_height)
                    | (self.phase == 2) & self.landing_candidate & contact.all(1) & (travel >= .075) & (landing_error <= .030)
                    & (height.abs() <= .025))
        if self.reentry:
            criteria &= ((self.phase != 1) | lift_supported)
        self.confirm.copy_(torch.where(live & criteria, self.confirm + 1, 0))
        advance = self.confirm == 2
        bonus = progress.new_tensor([.35, .60, 1.20, 0.])[self.phase] * advance * (self.phase >= self.highest_phase)
        self.phase += advance
        self.highest_phase.copy_(torch.maximum(self.highest_phase, self.phase))
        self.confirm[advance] = 0
        at_rest = live & (self.phase == 3) & contact.all(1) & (landing_error <= .040) & (speed <= .15) & (tilt <= .10)
        reward = torch.cat((progress * progress.new_tensor([.40, .80, .85]), bonus[:, None], 2.5 * dt * at_rest[:, None]), 1)
        if self.reentry:
            reward = torch.cat((reward, reload[:, None]), dim=1)
        return reward, at_rest, landing_error


class SidestepEnv:
    reward_names = ("velocity_track", "settle", "advancing_footfall", "swing_progress",
                    "tilt", "foot_slip", "action_rate", "failure")

    def __init__(self, stand, args, ground, has_fallen):
        self.stand = stand
        self.sim = stand.sim
        self.robot = stand.robot
        self.device = stand.device
        self.num_envs = stand.num_envs
        self.num_actions = 12
        self.dt = self.sim.step_dt
        self.episode_length_buf = stand.episode_length_buf
        self.max_episode_length = round(4. / self.dt)
        self.cfg = {}
        self.control_steps = 0
        self.evaluating = False
        self.short_evaluation = False
        self.wide_evaluation = False
        self.wide_goals = args.staged_wide_goals
        self.profile = args.sidestep_profile
        self.contact_step = self.profile in ("contact-step", "staged-step")
        self.sequence = (StagedStep(stand, args.staged_lift_height, args.staged_lift_reentry)
                         if self.profile == "staged-step" else None)
        self.obs_dim = 125 if self.contact_step else 123
        if self.sequence is not None:
            sequence_names = self.sequence.reward_names
            if self.sequence.reentry:
                sequence_names = (*sequence_names, "lost_support")
            self.reward_names = (*sequence_names, "tilt", "foot_slip", "action_rate", "failure")
            self.landing_distance = stand.zeros(1).flatten()
        elif self.contact_step:
            self.reward_names = (*self.reward_names, "weight_transfer", "supported_lift")
        self.speed_limit = .40 if self.profile == "brake" else .55
        self.settle_weight = 4. if self.profile == "brake" else 2.5
        self.footfall_weight = 1.20 if self.contact_step else .70 if self.profile == "single-step" else .45
        self.swing_weight = 1.50 if self.profile in ("single-step", "contact-step") else .75
        self.has_fallen = has_fallen
        self.action_scale = args.leg_action_scale
        self.leg = stand.moving_joints.bool().nonzero().flatten()
        assert len(self.leg) == self.num_actions
        self.base_pose = stand.poses[stand.pose_name][0].expand(self.num_envs, -1)
        self.reference = reference_data(self.robot)[0][0].expand(self.num_envs, -1)
        self.hold_action = (self.reference - stand.term._offset) / stand.term._scale
        self.goal = self.sim.scene.env_origins.clone()
        self.direction = stand.zeros(1).flatten()
        self.previous_action = stand.zeros(12)
        self.reward_sum = stand.zeros(len(self.reward_names))
        self.hold_steps = torch.zeros_like(self.episode_length_buf)
        self.footfalls = stand.zeros(2)
        self.feet_ids = [self.robot.body_names.index(n) for n in ("left_foot_link", "right_foot_link")]
        self.views = [self.sim.sim.physics_sim_view.create_rigid_contact_view(
            f"/World/envs/env_*/Robot0/{name}", filter_patterns=ground,
            max_contact_data_count=16 * self.num_envs) for name in ("left_foot_link", "right_foot_link")]
        assert all(view.sensor_count == self.num_envs for view in self.views)
        self.sole_offset = stand.tensor([.0101079, 0., -.0432508]).expand(self.num_envs, 2, 3)
        self.last_stance = stand.zeros(6).view(self.num_envs, 2, 3)
        self.stance_seen = self.footfalls.bool()
        self.air_steps = torch.zeros_like(self.footfalls, dtype=torch.long)
        self.air_height = torch.zeros_like(self.footfalls)
        if self.contact_step:
            mass = self.robot.root_physx_view.get_masses().sum(dim=1).to(self.device)
            self.body_weight = mass[:, None] * -self.sim.cfg.gravity_z
            self.load = stand.zeros(2)
            self.step_peak = stand.zeros(2)

    @torch.inference_mode()
    def reset_indices(self, ids):
        self.stand.reset_indices(ids)
        self.direction[ids] = (ids % 2).float() * 2. - 1.
        progress = 1. if self.evaluating else min(self.control_steps / (24 * 150), 1.)
        magnitude = .23 + .27 * progress + self.stand.noise((len(ids),), .07 + .03 * progress)
        if not self.evaluating and self.profile in ("single-step", "contact-step"):
            short = .235 + self.stand.noise((len(ids),), .065)
            medium = .40 + self.stand.noise((len(ids),), .07)
            magnitude = torch.where(self.stand.noise((len(ids),), 1.) < .50, short, medium)
        elif self.short_evaluation:
            magnitude = .235 + self.stand.noise((len(ids),), .065)
        if self.sequence is not None:
            magnitude = .10 + self.stand.noise((len(ids),), .02)
            if self.wide_evaluation:
                magnitude = .16 + self.stand.noise((len(ids),), .04)
            elif self.wide_goals and not self.evaluating:
                wide = .16 + self.stand.noise((len(ids),), .04)
                magnitude = torch.where(self.stand.noise((len(ids),), 1.) < 0., magnitude, wide)
            self.landing_distance[ids] = magnitude
            self.sequence.reset(ids)
        self.goal[ids, :2] = self.stand.home_xy[ids]
        self.goal[ids, 1] += self.direction[ids] * magnitude
        self.previous_action[ids] = 0.
        self.reward_sum[ids] = 0.
        self.hold_steps[ids] = 0
        self.footfalls[ids] = 0.
        self.stance_seen[ids] = False
        self.air_steps[ids] = 0
        self.air_height[ids] = 0.
        if self.contact_step:
            self.load[ids] = 0.
            self.step_peak[ids] = 0.
        self.sim.scene.write_data_to_sim()
        self.sim.sim.forward()

    def reset(self, seed):
        self.stand.generator.manual_seed(seed)
        self.reset_indices(self.stand.all_ids)
        return self.get_observations()

    def get_observations(self):
        d = self.robot.data
        root, quat = d.root_pos_w, d.root_quat_w
        origin = self.sim.scene.env_origins
        virtual_intercept = self.goal.clone()
        virtual_intercept[:, 2] = origin[:, 2] + ANCHOR_HEIGHT
        forward = self.stand.forward
        heading = quat_apply(quat, forward)[:, :2]
        heading = heading / heading.norm(dim=1, keepdim=True).clamp_min(1e-6)
        normal = quat_apply(d.body_link_quat_w[:, self.stand.racket_id], forward)
        opponent_xy = (self.sim.scene["robot_1"].data.root_pos_w - origin)[:, :2]
        no_ball = self.stand.zeros(3)
        ready = self.stand.zeros(1)
        phase = ready
        if self.sequence is not None:
            phase = self.sequence.phase[:, None] / 3.
            initialized = self.sequence.initialized
            virtual_intercept[initialized] = self.sequence.origin[initialized]
            virtual_intercept[initialized, 1] += self.direction[initialized] * self.landing_distance[initialized]
        # Mirror the exact 8330 channel order, transforms and scales for player 0 in ready mode.
        obs = torch.cat((d.joint_pos - self.reference, .1 * d.joint_vel, self.reference,
                         d.projected_gravity_b, d.root_lin_vel_b, .25 * d.root_ang_vel_b,
                         self.hold_action, no_ball, no_ball, quat_apply_inverse(quat, virtual_intercept - root),
                         normal, ready + IDLE_CLOCK, phase, ready, root - origin, heading, opponent_xy), dim=1)
        if self.contact_step:
            obs = torch.cat((obs, self.load), dim=1)
        return TensorDict({"policy": obs}, batch_size=[self.num_envs])

    def contact_feedback(self):
        data = self.robot.data
        positions = (data.body_link_pos_w[:, self.feet_ids]
                     + quat_apply(data.body_link_quat_w[:, self.feet_ids], self.sole_offset))
        force = torch.stack([view.get_contact_force_matrix(dt=self.sim.physics_dt)[..., 2].sum(1)
                             for view in self.views], dim=1)
        if self.contact_step:
            self.load.lerp_((force / self.body_weight).clamp(0., 2.), .35)
        contact = force >= 10.
        airborne = self.stance_seen & ~contact
        advance = (positions[..., 1] - self.last_stance[..., 1]) * self.direction[:, None]
        touched = contact & (self.air_steps >= 2) & (self.air_height >= .025) & (advance >= .08)
        self.air_steps.copy_(torch.where(airborne, self.air_steps + 1, 0))
        height = positions[..., 2] - self.last_stance[..., 2]
        self.air_height.copy_(torch.where(airborne, torch.maximum(self.air_height, height), 0.))
        self.last_stance.copy_(torch.where(contact[..., None], positions, self.last_stance))
        self.stance_seen |= contact
        velocity = data.body_link_lin_vel_w[:, self.feet_ids, :2]
        slip = ((velocity.norm(dim=2) - .10).clamp(0., 1.).square() * contact).sum(dim=1)
        foot_y = velocity[..., 1] * self.direction[:, None]
        swing = ((airborne & contact.flip(1) & (height >= .015)) * foot_y.clamp(0., .75)).sum(1)
        return touched, advance, slip, swing, height, airborne, positions, contact

    @torch.inference_mode()
    def step(self, actions):
        stand = self.stand
        data = self.robot.data
        dx, dy = (self.goal[:, :2] - data.root_pos_w[:, :2]).unbind(1)
        before_outside = (dx.square() + dy.square()) > .075 ** 2
        velocity_command = torch.where(before_outside, (1.5 * dy).clamp(-self.speed_limit, self.speed_limit), 0.)
        action = actions.clamp(-1., 1.)
        desired = self.base_pose.clone()
        desired[:, self.leg] += self.action_scale * action
        limits = data.soft_joint_pos_limits
        desired = desired.clamp(limits[..., 0], limits[..., 1])
        raw = (desired - stand.term._offset) / stand.term._scale
        self.sim.step(torch.cat((raw, stand.opp_action), dim=1))
        self.control_steps += 1
        self.episode_length_buf += 1
        offset = self.goal[:, :2] - data.root_pos_w[:, :2]
        error = offset.norm(dim=1)
        speed_xy = data.root_lin_vel_w[:, :2]
        speed = speed_xy.norm(dim=1)
        root_height = (data.root_pos_w - self.sim.scene.env_origins)[:, 2]
        fell = self.has_fallen(data.projected_gravity_b, root_height)
        racket_floor = self.sim.lowest_racket_clearance <= .002
        failed = fell | racket_floor | self.sim.nonfoot_ground
        timeout = (self.episode_length_buf >= self.max_episode_length) & ~failed
        done = failed | timeout
        at_rest = (error <= .075) & (speed <= .15) & ~failed
        touched, advance, slip, swing, height, airborne, feet, contact = self.contact_feedback()
        touched &= ~failed[:, None]
        had_step = self.footfalls.sum(1) > 0
        self.footfalls += touched
        stepped = self.footfalls.sum(1) > 0
        vy = speed_xy[:, 1]
        track = (torch.exp(-((vy - velocity_command) / .22).square())
                 - torch.exp(-(velocity_command / .22).square()))
        tilt = data.projected_gravity_b[:, :2].square().sum(1)
        if self.contact_step:
            track *= torch.where(stepped, 1., .25)
            earned_settle = at_rest & stepped
        else:
            earned_settle = at_rest
        rewards = torch.stack((4. * self.dt * track * before_outside - .5 * self.dt * speed_xy[:, 0].square(),
                               self.settle_weight * self.dt * earned_settle,
                               self.footfall_weight * (touched * (advance / .15).clamp(0., 1.)).sum(1) * before_outside,
                               self.swing_weight * self.dt * swing * before_outside,
                               -.75 * self.dt * tilt,
                               -.50 * self.dt * slip,
                               -.035 * self.dt * (action - self.previous_action).square().mean(1),
                               -4. * failed), dim=1)
        if self.sequence is not None:
            stage_rewards, at_rest, error = self.sequence.step(
                feet, contact, self.load, self.direction, self.landing_distance, speed, tilt, failed, self.dt)
            rewards = torch.cat((stage_rewards, rewards[:, 4:]), dim=1)
            stepped = self.sequence.phase == 3
        elif self.contact_step:
            lead = (self.direction < 0.).long()[:, None]
            trailing = 1 - lead
            support_load = self.load.gather(1, trailing).flatten()
            swing_load = self.load.gather(1, lead).flatten()
            rise = height.gather(1, lead).flatten()
            unloaded = airborne.gather(1, lead).flatten()
            potential = contact_step_potentials(support_load, swing_load, rise, unloaded)
            eligible = before_outside & ~had_step & ~failed
            credit = (potential - self.step_peak).clamp_min(0.) * eligible[:, None]
            self.step_peak.add_(credit)
            rewards = torch.cat((rewards, credit * rewards.new_tensor([.25, .55])), dim=1)
        self.previous_action.copy_(action)
        self.hold_steps.copy_(torch.where(at_rest, self.hold_steps + 1, 0))
        self.reward_sum += rewards
        settled = timeout & (self.hold_steps >= round(.75 / self.dt))
        success = settled & stepped
        result = {"success": success, "settled": settled, "stepped": stepped, "fell": fell,
                  "racket_floor": racket_floor, "error_m": error, "hold_s": self.hold_steps * self.dt,
                  "speed_ms": speed, "positive_y": self.direction > 0}
        if self.sequence is not None:
            result.update(unloaded=self.sequence.highest_phase >= 1, lifted=self.sequence.highest_phase >= 2,
                          landed=self.sequence.phase >= 3, landing_error_m=error)
            if self.sequence.reentry:
                result.update(reloaded=self.sequence.reentries > 0, unload_retries=self.sequence.reentries.clone())
        extras = {"time_outs": timeout, "results": result}
        if done.any():
            logs = {f"Reward/{name}": self.reward_sum[done, i].mean() for i, name in enumerate(self.reward_names)}
            logs.update({f"Sidestep/{key}": value[done].float() for key, value in result.items() if key != "positive_y"})
            for label, direction in (("left", result["positive_y"]), ("right", ~result["positive_y"])):
                group = done & direction
                if group.any():
                    logs[f"Sidestep/{label}_success"] = success[group].float()
            extras["log"] = logs
            self.reset_indices(done.nonzero().flatten())
        return self.get_observations(), rewards.sum(1), done, extras


@torch.inference_mode()
def evaluate(env, policy, seed):
    env.evaluating = True
    obs = env.reset(seed)
    pending = torch.ones(env.num_envs, dtype=torch.bool, device=env.device)
    results = {}
    for _ in range(env.max_episode_length):
        obs, _, done, extras = env.step(policy(obs))
        finish = pending & done
        for key, values in extras["results"].items():
            if key not in results:
                results[key] = torch.zeros_like(values)
            results[key][finish] = values[finish]
        pending &= ~done
        if not pending.any():
            break
    assert not pending.any()
    positive = results["positive_y"]
    counts = ("success", "settled", "stepped", "fell", "racket_floor")
    if env.sequence is not None:
        counts += ("unloaded", "lifted", "landed")
        if env.sequence.reentry:
            counts += ("reloaded",)
    return {label: {"trials": int(mask.sum()),
                    **{key: int(results[key][mask].sum()) for key in counts},
                    "mean_error_m": float(results["error_m"][mask].mean())}
            for label, mask in (("left", positive), ("right", ~positive))}


def run(stand, args, ground, write_json, has_fallen):
    torch.manual_seed(args.seed)
    env = SidestepEnv(stand, args, ground, has_fallen)
    stand.perturb = True
    obs = env.reset(args.seed)
    assert obs["policy"].shape == (env.num_envs, env.obs_dim)
    if args.sidestep_smoke:
        assert args.updates == 0
        observed_load = False
        for _ in range(env.max_episode_length):
            obs, reward, _, _ = env.step(torch.zeros(env.num_envs, env.num_actions, device=env.device))
            assert torch.isfinite(obs["policy"]).all() and torch.isfinite(reward).all()
            if env.contact_step:
                torch.testing.assert_close(obs["policy"][:, -2:], env.load)
                observed_load |= bool((env.load > .1).any())
        assert observed_load or not env.contact_step
        write_json("smoke.json", {"obs": env.obs_dim, "actions": 12, "courts": env.num_envs,
                                  "updates": 0, "seed": args.seed, "profile": env.profile,
                                  "observed_load": observed_load})
        print("SIDESTEP_SMOKE_OK", flush=True)
        return
    cfg = RslRlOnPolicyRunnerCfg(
        num_steps_per_env=24, max_iterations=args.updates, save_interval=10, seed=args.seed,
        device=env.device, experiment_name="sidestep_velocity", logger="tensorboard",
        obs_groups={"policy": ["policy"], "critic": ["policy"]},
        policy=RslRlPpoActorCriticCfg(init_noise_std=.32, noise_std_type="log", actor_obs_normalization=True,
                                   critic_obs_normalization=True, actor_hidden_dims=[128, 128],
                                   critic_hidden_dims=[128, 128], activation="elu"),
        algorithm=RslRlPpoAlgorithmCfg(value_loss_coef=1., use_clipped_value_loss=True, clip_param=.2, entropy_coef=.003,
                                     num_learning_epochs=4, num_mini_batches=4, learning_rate=3e-4, schedule="adaptive",
                                     gamma=.99, lam=.95, desired_kl=.01, max_grad_norm=1.),
    ).to_dict()
    write_json("config.json", {"courts": env.num_envs, "obs_dim": env.obs_dim, "actions": 12,
                               "initialization": str(args.resume_checkpoint) if args.resume_checkpoint else "random",
                               "profile": env.profile, "speed_limit_ms": env.speed_limit,
                               "settle_weight": env.settle_weight, "footfall_weight": env.footfall_weight,
                               "swing_weight": env.swing_weight,
                               "load_normalization": "vertical force / robot weight, EMA .35" if env.contact_step else None,
                               "contact_step_credit": {"transfer": .25, "lift": .55, "pre_step_velocity_multiplier": .25,
                                                       "settle_requires_step": True} if env.profile == "contact-step" else None,
                               "staged_step": {"goal_range_m": [.08, .12], "height_m": env.sequence.lift_height,
                                               "reentry": env.sequence.reentry, "xy_tolerance_m": .03,
                                               "wide_goals_m": [.12, .20] if env.wide_goals else None,
                                               "phase_obs_index": 114, "hold_seconds": .75} if env.sequence is not None else None,
                               "action_scale_rad": env.action_scale, "obs_adapter": "8330 ready layout; virtual interception field",
                               "episode_s": 4., "control_dt": env.dt, "curriculum_updates": 150 if env.sequence is None else 0,
                               "start_distance_m": [.16, .30] if env.sequence is None else [.08, .12],
                               "final_distance_m": [.40, .60] if env.sequence is None else [.08, .12],
                               "success_radius_m": .075 if env.sequence is None else .040,
                               "success_speed_ms": .15, "hold_s": .75,
                               "reward_terms": env.reward_names, "runner": cfg})
    runner = OnPolicyRunner(env, cfg, log_dir=str(args.output / "ppo"), device=env.device)
    if args.resume_checkpoint:
        runner.load(str(args.resume_checkpoint), load_optimizer=True, map_location=env.device)
        runner.current_learning_iteration += 1
        env.control_steps = 24 * runner.current_learning_iteration
    print("SIDESTEP_PPO_START", env.num_envs, runner.current_learning_iteration, args.updates, env.profile, flush=True)
    runner.learn(args.updates)
    policy = runner.get_inference_policy(device=env.device)
    stand.perturb = False
    result = {"nominal": evaluate(env, policy, args.evaluation_seed)}
    stand.perturb = True
    result["perturbed"] = evaluate(env, policy, args.evaluation_seed + 1)
    if env.profile in ("single-step", "contact-step"):
        stand.perturb = False
        env.short_evaluation = True
        result["short_nominal"] = evaluate(env, policy, args.evaluation_seed)
    if env.sequence is not None and env.wide_goals:
        stand.perturb = False
        env.wide_evaluation = True
        result["wide_nominal"] = evaluate(env, policy, args.evaluation_seed)
    write_json("evaluation.json", result)
    print("SIDESTEP_EVAL", result, flush=True)
