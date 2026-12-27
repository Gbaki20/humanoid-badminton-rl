
"""Train whole-body sidesteps with the 8330 receive pose as the entry and exit state."""

import json
import math
import os

import torch
from isaaclab.utils.math import quat_apply, quat_apply_inverse
from rsl_rl.runners import OnPolicyRunner
from tensordict import TensorDict

from train_sidestep_velocity import SidestepEnv
from train_serve20 import RslRlOnPolicyRunnerCfg, RslRlPpoActorCriticCfg, RslRlPpoAlgorithmCfg


PROGRESS_WEIGHT = 20.
NETWORK_OUTPUT_CLIP = 10.
FOOT_SPACING_WEIGHT = 25.
BALANCED_SECONDS_WEIGHT = .25
NO_PROGRESS_WINDOW_S = 1.5
PROGRESS_REFRESH_DISTANCE_M = .03
MAX_STEP_LENGTH_M = .20
STEP_TARGET_MARGIN_M = .05
STEP_EXCESS_WEIGHT = 1000.
SUPPORT_SLIP_SPEED_MPS = .10
SUPPORT_SLIP_WEIGHT = 40.
EXCESS_TILT_LIMIT_RAD = math.radians(35.)
EXCESS_TILT_SCALE_RAD = math.radians(15.)
EXCESS_TILT_WEIGHT = 3.


def balanced_progress_value(net_progress, balanced_seconds):
    return net_progress * (BALANCED_SECONDS_WEIGHT * balanced_seconds)


def update_progress_window(error, best_error, last_progress_step, step, window_steps):
    improved = error <= best_error - PROGRESS_REFRESH_DISTANCE_M
    best_error = torch.where(improved, error, best_error)
    last_progress_step = torch.where(improved, step, last_progress_step)
    expired = step - last_progress_step >= window_steps
    return best_error, last_progress_step, expired


def swing_overshoot(previous_support_xy, foot_xy, target_xy, swing_or_landing):
    distance = (foot_xy - previous_support_xy).norm(dim=-1)
    remaining = (target_xy - previous_support_xy).norm(dim=-1)
    limit = (remaining + STEP_TARGET_MARGIN_M).clamp_max(MAX_STEP_LENGTH_M)
    excess = (distance - limit).clamp_min(0.)
    return distance * swing_or_landing, excess * swing_or_landing


class WholeBodyMove(SidestepEnv):
    def __init__(self, stand, args, ground, has_fallen):
        super().__init__(stand, args, ground, has_fallen)
        self.reference = stand.poses[stand.pose_name][0].expand(self.num_envs, -1)
        self.reward_names = ("feet_progress", "arrival_bonus", "foot_spacing", "step_length_excess", "support_foot_slip", "excess_tilt", "root_tilt",
                             "low_root", "joint_angle_change", "joint_velocity_change", "failure", "duration_s", "target_proximity", "yaw",
                             "racket_ground_pressure","backward_lean","upper_ready_pose","upper_vel")
        ref=json.loads((args.pose_json.parent/"midreceive-frame0.json").read_text())
        assert list(self.robot.joint_names)==ref["joint_names"]
        self.upper_ids=(~stand.moving_joints.bool()).nonzero().flatten()
        assert self.upper_ids.tolist()==[0,1,2,3,4,5,6,9,10,13,14]
        self.upper_ref=self.reference.new_tensor(ref["q"])[self.upper_ids]
        self.sim.racket_impulse=stand.zeros(1).flatten()
        self.sim.racket_seconds=stand.zeros(1).flatten()
        self.num_actions = 23
        self.obs_dim = 225
        self.previous_action = stand.zeros(23)
        self.history = stand.zeros(2 * 69).view(self.num_envs, 2, 69)
        self.exit_hold = torch.zeros_like(self.episode_length_buf)
        self.first_ready_step = torch.full_like(self.exit_hold, -1)
        self.first_footfall_step = self.first_ready_step.clone()
        self.episode_steps = self.exit_hold.clone()
        self.time_bin = torch.zeros_like(self.exit_hold,dtype=torch.long)
        self.time_factors = stand.tensor([1.,.90,.85,.80,.75,.70])
        self.time_cut = stand.tensor([.10,.20,.40,.70,.90])
        self.time_rng = torch.Generator(device=self.device).manual_seed(args.seed+10000)
        self.eval_bin = 0
        self.timing_buffer = {}
        for k in ("age","index","strict_hold","misses","successes","strict_count","stalled"):
            setattr(self,k,self.exit_hold.clone())
        self.best = stand.zeros(1).flatten()
        self.bounds = stand.tensor([0.,.15,.5,1.,1.5,2.,3.])
        self.cut = stand.tensor([.05,.20,.45,.70,.90])
        self.draws = stand.zeros(18).view(self.num_envs,6,3)
        self.progress_checkpoint_error = stand.zeros(1).flatten()
        self.last_progress_step = torch.zeros_like(self.exit_hold)
        self.no_progress_window_steps = round(NO_PROGRESS_WINDOW_S / self.dt)
        self.balanced_duration = stand.zeros(1).flatten()
        self.net_feet_progress = torch.zeros_like(self.balanced_duration)
        self.previous_progress_value = torch.zeros_like(self.balanced_duration)
        self.max_step_length = torch.zeros_like(self.balanced_duration)
        self.max_step_excess = torch.zeros_like(self.balanced_duration)
        self.supported_previous_step = torch.zeros_like(self.load, dtype=torch.bool)
        self.support_foot_travel = torch.zeros_like(self.balanced_duration)
        self.max_tilt_deg = torch.zeros_like(self.balanced_duration)
        self.initial_distance = stand.zeros(1).flatten()
        self.target_feet_xy = stand.zeros(4).view(self.num_envs, 2, 2)
        self.travel_direction = stand.zeros(2)
        self.reward_sum = stand.zeros(len(self.reward_names))
        self.scale = self.reference.new_full((23,), .22)
        self.scale[self.leg] = .38
        self.ready_height = stand.poses[stand.pose_name][1]
        self.max_episode_length = round(10. / self.dt)
        self.racket_contact = self.sim.sim.physics_sim_view.create_rigid_contact_view(
            "/World/envs/env_*/Robot0/racket_link", filter_patterns=ground,
            max_contact_data_count=16 * self.num_envs)
        assert self.racket_contact.sensor_count == self.num_envs
        self.racket_force_peak = stand.zeros(1).flatten()
        self.sim.move_racket_view = self.racket_contact
        self.sim.move_racket_peak = self.racket_force_peak
        stand.home_xy[:] = self.sim.scene.env_origins[:, :2] + stand.tensor([-3.2570832, -.1154030])
        with torch.inference_mode():
            stand.reset_indices(stand.all_ids)
            self.sim.scene.write_data_to_sim()
            self.sim.sim.forward()
            self.sim.scene.update(self.sim.physics_dt)
            nominal = self.foot_xy()[0] - self.sim.scene.env_origins[0, :2]
        self.foot_offsets = nominal - nominal.mean(0)
        self.nominal_center_offset = nominal.mean(0) - (stand.home_xy[0] - self.sim.scene.env_origins[0, :2])
        self.nominal_gap = (nominal[0] - nominal[1]).norm()
        assert .10 < self.nominal_gap < 1.
        self.gap_lower = .65 * self.nominal_gap
        self.gap_upper = 1.45 * self.nominal_gap
        configured = json.loads(args.pose_json.read_text())
        assert abs(float(self.nominal_gap) - configured["nominal_gap_m"]) < .004
        court = self.sim.cfg.court
        lower = stand.tensor([-court.half_length + .12, -court.singles_half_width + .09])
        upper = stand.tensor([-.20, court.singles_half_width - .09])
        self.lower = lower - self.foot_offsets.min(0).values
        self.upper = upper - self.foot_offsets.max(0).values

    def foot_xy(self):
        d = self.robot.data
        sole = d.body_link_pos_w[:, self.feet_ids] + quat_apply(d.body_link_quat_w[:, self.feet_ids], self.sole_offset)
        return sole[..., :2]

    def proprioception(self):
        d = self.robot.data
        return torch.cat((d.joint_pos - self.reference, .1 * d.joint_vel, self.previous_action), 1)

    @torch.inference_mode()
    def reset_indices(self, ids):
        start = self.lower + (self.upper-self.lower)*(self.stand.noise((len(ids),2),1.)+1)*.5
        self.draws[ids]=(self.stand.noise((len(ids),6,3),1.)+1)*.5
        self.stand.home_xy[ids]=self.sim.scene.env_origins[ids,:2]+start-self.nominal_center_offset
        self.stand.reset_indices(ids)
        self.index[ids]=self.misses[ids]=self.successes[ids]=self.strict_count[ids]=0
        self.new_goal(ids,start)
        self.previous_action[ids] = 0.
        self.reward_sum[ids] = 0.
        self.load[ids] = 0.
        self.exit_hold[ids] = 0
        self.last_progress_step[ids] = 0
        self.balanced_duration[ids] = 0.
        self.net_feet_progress[ids] = 0.
        self.previous_progress_value[ids] = 0.
        self.max_step_length[ids] = 0.
        self.max_step_excess[ids] = 0.
        self.supported_previous_step[ids] = False
        self.support_foot_travel[ids] = 0.
        self.max_tilt_deg[ids] = 0.
        self.first_ready_step[ids] = -1
        self.first_footfall_step[ids] = -1
        self.stance_seen[ids] = False
        self.air_steps[ids] = 0
        self.air_height[ids] = 0.
        self.sim.scene.write_data_to_sim()
        self.sim.sim.forward()
        self.history[ids] = self.proprioception()[ids, None, :].expand(-1, 2, -1)

    def new_goal(self,ids,start):
        u=self.draws[ids,self.index[ids]]
        k=(u[:,0:1]>=self.cut).sum(1)
        r=torch.lerp(self.bounds[k],self.bounds[k+1],u[:,1])
        theta=u[:,2]*(2*math.pi)
        direction=torch.stack((theta.cos(),theta.sin()),1)
        center=start.clamp(self.lower,self.upper)
        target=center+direction*r[:,None]
        # Reflect outward components at the starting center, preserving radius.
        target=torch.where((target<self.lower)|(target>self.upper),2*center-target,target)
        # Radius can exceed half the width. Rotate only proposals that still
        # violate the bounds after reflection, preserving the sampled radius.
        bad=((target<self.lower)|(target>self.upper)).any(1,keepdim=True)
        inward=torch.where(center<=(self.lower+self.upper)*.5,1.,-1.)
        target=torch.where(bad,center+inward*(r[:,None]/math.sqrt(2.)),target)
        origins=self.sim.scene.env_origins[ids]
        self.goal[ids,:2]=origins[:,:2]+target
        self.goal[ids,2]=origins[:,2]+self.ready_height
        self.target_feet_xy[ids]=self.goal[ids,None,:2]+self.foot_offsets
        travel=target-start
        distance=travel.norm(dim=1)
        self.initial_distance[ids]=distance
        self.travel_direction[ids]=travel/distance[:,None].clamp_min(1e-6)
        if self.evaluating:
            self.time_bin[ids]=self.eval_bin
        else:
            u_time=torch.rand(distance.shape,device=self.device,generator=self.time_rng)
            self.time_bin[ids]=(u_time[:,None]>=self.time_cut).sum(1)
        deadline=(.8+distance)*self.time_factors[self.time_bin[ids]]
        self.episode_steps[ids]=(deadline/self.dt).ceil().long()
        self.exit_hold[ids]=self.strict_hold[ids]=self.age[ids]=0
        self.stalled[ids]=0
        self.best[ids]=float("inf")

    def get_observations(self):
        d = self.robot.data
        q = d.root_quat_w
        heading = quat_apply(q, self.stand.forward)[:, :2]
        heading /= heading.norm(dim=1, keepdim=True).clamp_min(1e-6)
        goal = quat_apply_inverse(q, self.goal - d.root_pos_w)
        time = (1. - self.age / self.episode_steps.clamp_min(1)).clamp(0., 1.)
        current = torch.cat((self.proprioception(), d.projected_gravity_b, d.root_lin_vel_b,
                             .25 * d.root_ang_vel_b, goal, self.load, heading,
                             self.initial_distance[:, None], time[:, None]), 1)
        return TensorDict({"policy": torch.cat((current, self.history.flatten(1)), 1)}, batch_size=[self.num_envs])

    @torch.inference_mode()
    def step(self, actions):
        d = self.robot.data
        previous = self.proprioception()
        error_before = (self.foot_xy() - self.target_feet_xy).norm(dim=2).mean(1)
        self.progress_checkpoint_error.copy_(torch.where(self.episode_length_buf == 0, error_before,
                                                         self.progress_checkpoint_error))
        q_before = d.joint_pos.clone()
        dq_before = d.joint_vel.clone()
        action = actions.clamp(-NETWORK_OUTPUT_CLIP, NETWORK_OUTPUT_CLIP)
        limits = d.joint_pos_limits
        desired = (self.reference + action * self.scale).clamp(limits[..., 0], limits[..., 1])
        term = self.stand.term
        raw = (desired - term._offset) / term._scale
        self.sim.step(torch.cat((raw, self.stand.opp_action), dim=1))
        self.episode_length_buf += 1

        height = (d.root_pos_w - self.sim.scene.env_origins)[:, 2]
        speed = d.root_lin_vel_w[:, :2].norm(dim=1)
        racket_clearance = self.sim.lowest_racket_clearance.clone()
        racket_force = self.racket_force_peak.clone()
        racket_floor = racket_force >= 2.
        failed = self.sim.nonfoot_ground.clone()

        prior_air = self.air_steps.clone()
        prior_stance = self.last_stance[..., :2].clone()
        prior_contact = self.stance_seen.clone()
        _, _, _, _, _, _, feet, contact = self.contact_feedback()
        supporting = self.supported_previous_step & contact
        self.supported_previous_step.copy_(contact)
        support_travel = (feet[..., :2] - prior_stance).norm(dim=-1) * supporting
        self.support_foot_travel.add_(support_travel.sum(1))
        slip_overspeed = (support_travel / self.dt - SUPPORT_SLIP_SPEED_MPS).clamp_min(0.)
        tilt = torch.acos((-d.projected_gravity_b[:, 2]).clamp(-1., 1.))
        self.max_tilt_deg.copy_(torch.maximum(self.max_tilt_deg, torch.rad2deg(tilt)))
        tilt_excess = (tilt - EXCESS_TILT_LIMIT_RAD).clamp_min(0.) / EXCESS_TILT_SCALE_RAD
        swing_or_landing = prior_contact & (~contact | (prior_air > 0))
        step_length, step_excess = swing_overshoot(prior_stance, feet[..., :2],
                                                   self.target_feet_xy, swing_or_landing)
        self.max_step_length.copy_(torch.maximum(self.max_step_length, step_length.amax(1)))
        self.max_step_excess.copy_(torch.maximum(self.max_step_excess, step_excess.amax(1)))
        advance = ((feet[..., :2] - prior_stance) * self.travel_direction[:, None]).sum(2)
        footfall = (contact & prior_contact & (prior_air >= 3) & (advance >= .07)).any(1) & ~failed
        self.first_footfall_step.copy_(torch.where(footfall & (self.first_footfall_step < 0),
                                                   self.episode_length_buf, self.first_footfall_step))
        error = (feet[..., :2] - self.target_feet_xy).norm(dim=2)
        self.age+=1
        self.best.copy_(torch.minimum(self.best,torch.minimum(error_before,error.mean(1))))
        gap = (feet[:, 0, :2] - feet[:, 1, :2]).norm(dim=1)
        gap_excess = (self.gap_lower - gap).clamp_min(0.) + (gap - self.gap_upper).clamp_min(0.)
        balanced = contact.any(1) & ~failed
        self.balanced_duration.add_(balanced * self.dt)
        progress_reward=PROGRESS_WEIGHT*(error_before-error.mean(1))
        self.net_feet_progress.add_(progress_reward)
        heading=quat_apply(d.root_quat_w,self.stand.forward)[:,:2]
        cos=heading[:,0]/heading.norm(dim=1).clamp_min(1e-6)
        ready=(error<=.15).all(1)&contact.all(1)&(speed<=.30)&(cos>=math.cos(math.pi/6))&~failed
        strict=(error<=.04).all(1)&contact.all(1)&(speed<=.15)&~failed
        self.exit_hold.copy_(torch.where(ready,self.exit_hold+1,0))
        self.strict_hold.copy_(torch.where(strict,self.strict_hold+1,0))
        sustained=self.exit_hold>=round(.20/self.dt)
        self.strict_count+=(self.strict_hold==round(.20/self.dt)).long()*(self.stalled==0)
        self.stalled|=(self.strict_hold>=round(.20/self.dt)).long()
        self.first_ready_step.copy_(torch.where(sustained&(self.first_ready_step<0),self.episode_length_buf,self.first_ready_step))
        self.successes+=sustained.long()
        expired=self.age>=self.episode_steps
        self.misses.copy_(torch.where(sustained,0,self.misses+((expired)&(self.initial_distance-self.best<.03)).long()))
        self.misses.masked_fill_(expired&(self.initial_distance-self.best>=.03),0)
        stall_timeout=(self.misses>=3)&~failed
        end=sustained|expired|failed|(self.episode_length_buf>=self.max_episode_length)
        timeout=((self.episode_length_buf>=self.max_episode_length)|(end&(self.index>=5)))&~failed&~stall_timeout
        done=failed|stall_timeout|timeout
        pitch=torch.asin(d.projected_gravity_b[:,0].clamp(-1.,1.))
        upper_mse=(d.joint_pos[:,self.upper_ids]-self.upper_ref).abs().sub(.2).clamp_min(0.).square().mean(1)
        rewards=torch.stack((
            progress_reward,
            (10.-5.*self.age/self.episode_steps)*sustained,
            -FOOT_SPACING_WEIGHT * self.dt * gap_excess,
            -STEP_EXCESS_WEIGHT * self.dt * step_excess.square().sum(1),
            -SUPPORT_SLIP_WEIGHT * self.dt * slip_overspeed.square().sum(1),
            -EXCESS_TILT_WEIGHT * self.dt * tilt_excess.square(),
            -2.3 * self.dt * (1. + d.projected_gravity_b[:, 2]).clamp_min(0.),
            -3. * self.dt * (.55 - height).clamp_min(0.),
            -.02 * self.dt * ((d.joint_pos - q_before) / .08).square().mean(1),
            -.04 * self.dt * (d.joint_vel - dq_before).square().mean(1),
            -8. * failed,
            .5*self.dt*balanced,
            4*self.dt*torch.exp(-(error.mean(1)/.25).square()),
            -2*self.dt*(1-cos),
            -3*self.sim.racket_seconds-.10*self.sim.racket_impulse,
            -6*self.dt*((-pitch-math.radians(5)).clamp_min(0.)/math.radians(15)).square(),
            torch.zeros_like(upper_mse),
            -.05*self.dt*d.joint_vel[:,self.upper_ids].square().mean(1),
        ), 1)
        self.history[:, 1].copy_(self.history[:, 0])
        self.history[:, 0].copy_(previous)
        self.previous_action.copy_(action)
        self.reward_sum += rewards
        result = {"ready": sustained, "reached_and_stood": self.first_ready_step >= 0,
                  "ready_within_1s": (self.first_ready_step >= 0) & (self.first_ready_step * self.dt <= 1.),
                  "footfall_within_1s": (self.first_footfall_step >= 0) & (self.first_footfall_step * self.dt <= 1.),
                  "arrival_s": self.first_ready_step * self.dt, "balanced_duration_s": self.balanced_duration.clone(),
                  "raw_feet_progress": self.net_feet_progress.clone(),
                  "max_step_length_m": self.max_step_length.clone(),
                  "max_step_excess_m": self.max_step_excess.clone(),
                  "support_foot_travel_m": self.support_foot_travel.clone(),
                  "max_tilt_deg": self.max_tilt_deg.clone(),
                  "initial_distance_m": self.initial_distance.clone(), "feet_error_m": error.mean(1),
                  "failure": failed, "stall_timeout": stall_timeout, "racket_floor": racket_floor,
                  "racket_clearance_m": racket_clearance, "racket_ground_force_n": racket_force}
        extras = {"time_outs": timeout, "results": result}
        result.update(success_fraction=self.successes/(self.index+1),strict_fraction=self.strict_count/(self.index+1),
                      goals=(self.index+1).clone(),successes=self.successes.clone())
        extras["goal_end"]=end
        extras["goal_yaw"]=torch.rad2deg(cos.clamp(-1,1).acos())
        timing_logs={}
        if not self.evaluating and end.any():
            for i,key in enumerate(("normal","short10","short15","short20","short25","short30")):
                sel=end & (self.time_bin==i)
                timing_logs["Timing/"+key+"_fraction"]=(self.time_bin[end]==i).float()
                if sel.any():
                    timing_logs["Timing/"+key+"_success"]=sustained[sel].float()
                    timing_logs["Timing/"+key+"_failure"]=failed[sel].float()
                    timing_logs["Timing/"+key+"_error_m"]=error[sel].mean(1)

        switch=(end&~done).nonzero().flatten()
        if switch.numel():
            self.index[switch]+=1
            self.new_goal(switch,feet[switch,:,:2].mean(1)-self.sim.scene.env_origins[switch,:2])
        if done.any():
            logs = {f"Reward/{name}": self.reward_sum[done, i].mean() for i, name in enumerate(self.reward_names)}
            logs["Reward/total"]=self.reward_sum[done].sum(1).mean()
            logs.update({f"WholeBody/{name}": values[done].float() for name, values in result.items() if name != "arrival_s"})
            arrivals = done & result["reached_and_stood"]
            if arrivals.any():
                logs["WholeBody/arrival_s_given_reached"] = result["arrival_s"][arrivals]
            extras["log"] = logs
            self.reset_indices(done.nonzero().flatten())
        # Keep every finished goal, flush alongside the usual episode metrics.
        for name,values in timing_logs.items():
            self.timing_buffer.setdefault(name,[]).append(values)
        if "log" in extras and self.timing_buffer:
            extras["log"].update({name:torch.cat(vals) for name,vals in self.timing_buffer.items()})
            self.timing_buffer.clear()
        return self.get_observations(), rewards.sum(1), done, extras


@torch.inference_mode()
def evaluate(env, policy, seed):
    env.evaluating = True
    obs = env.reset(seed)
    pending = torch.ones(env.num_envs, dtype=torch.bool, device=env.device)
    rows=[]
    for _ in range(env.max_episode_length):
        obs,_,done,info=env.step(policy(obs))
        res=info["results"]
        mask=pending&info["goal_end"]
        rows.append(torch.stack([res[k].float() for k in ("goals","initial_distance_m","feet_error_m","ready","failure","strict_fraction")]+[info["goal_yaw"]],1)[mask])
        pending &= ~done
        if not pending.any():break
    assert not pending.any()
    a=torch.cat(rows).cpu()
    def summary(x):
        return dict(n=len(x),success=float(x[:,3].mean()),error=float(x[:,2].mean()),yaw=float(x[:,6].mean())) if len(x) else {}
    first=a[a[:,0]==1]
    return dict(seed=seed,episodes=len(first),falls=int(a[:,4].sum()),all_targets=summary(a),first=summary(first),
                strict_first=float(first[:,5].mean()),bins=[summary(first[(first[:,1]>=lo)&(first[:,1]<hi)]) for lo,hi in (zip([0,.15,.5,1,1.5,2],[.15,.5,1,1.5,2,3.01]) if len(env.bounds)==7 else zip([0,.15,.5,1,1.5],[.15,.5,1,1.5,2.01]))])


def run(stand, args, ground, write_json, has_fallen):
    torch.manual_seed(args.seed)
    env = WholeBodyMove(stand, args, ground, has_fallen)
    stand.perturb = False
    env.reset(args.seed)
    cfg = RslRlOnPolicyRunnerCfg(
        num_steps_per_env=24, max_iterations=args.updates, save_interval=25, seed=args.seed,
        device=env.device, experiment_name="wholebody_receive_move", logger="tensorboard",
        obs_groups={"policy": ["policy"], "critic": ["policy"]},
        policy=RslRlPpoActorCriticCfg(init_noise_std=.28, noise_std_type="log", actor_obs_normalization=True,
                                   critic_obs_normalization=True, actor_hidden_dims=[256, 256, 128],
                                   critic_hidden_dims=[256, 256, 128], activation="elu"),
        algorithm=RslRlPpoAlgorithmCfg(value_loss_coef=1., use_clipped_value_loss=True, clip_param=.2, entropy_coef=.003,
                                     num_learning_epochs=4, num_mini_batches=4, learning_rate=3e-4, schedule="adaptive",
                                     gamma=.99, lam=.95, desired_kl=.01, max_grad_norm=1.),
    ).to_dict()
    write_json("config.json", {"input": env.obs_dim, "actions": env.num_actions, "courts": env.num_envs,
                               "posture":{"reference":"midreceive-frame0.json","upper_ids":env.upper_ids.tolist(),"upper_mse":0.,"upper_deadband_rad":.2,"upper_vel":.05,"contact_per_s":3.,"contact_per_Ns":.10,"backward_deg":5,"backward_scale_deg":15,"backward_weight":6.},
                               "updates": args.updates, "checkpoint_start": str(args.resume_checkpoint) if args.resume_checkpoint else "random", "training_seed": args.seed,
                               "eval_seed": args.evaluation_seed, "episode_s": "10s or six goals or three stagnant goals", "control_dt": env.dt,
                               "target_bounds_xy_m": [env.lower.tolist(), env.upper.tolist()],
                               "start_bounds_xy_m": [env.lower.tolist(), env.upper.tolist()],
                               "spawn_target_sampling": "radius bins 0/.15/.5/1/1.5/2/3 probabilities .05/.15/.25/.25/.20/.10 reflected with inward diagonal fallback; (0.8+d) s x [1,.90,.85,.80,.75,.70], p=[.1,.1,.2,.3,.2,.1]",
                               "time_seed":args.seed+10000, "time_probabilities":[.1,.1,.2,.3,.2,.1],"time_factors":[1.,.90,.85,.80,.75,.70],
                               "nominal_foot_offsets_xy_m": env.foot_offsets.tolist(),
                               "nominal_gap_m": float(env.nominal_gap),
                               "foot_spacing_window_m": [float(env.gap_lower), float(env.gap_upper)],
                               "ready_deadline_s": 1., "reset_pose": args.pose_json.name,
                               "reference_file": str(args.pose_json), "output_scales": {"leg": .38, "other": .22}, "network_output_clip": [-NETWORK_OUTPUT_CLIP, NETWORK_OUTPUT_CLIP],
                               "progress_weight": PROGRESS_WEIGHT, "foot_spacing_weight": FOOT_SPACING_WEIGHT,
                                 "duration_weight": .5, "progress_product": False, "revoke_progress_on_failure": False,
                                 "no_progress_window_s": NO_PROGRESS_WINDOW_S,
                                 "refresh_progress_distance_m": PROGRESS_REFRESH_DISTANCE_M,
                                 "max_step_length_m": MAX_STEP_LENGTH_M, "step_target_margin_m": STEP_TARGET_MARGIN_M,
                                 "step_excess_weight": STEP_EXCESS_WEIGHT,
                                 "support_slip_speed_mps": SUPPORT_SLIP_SPEED_MPS,
                                 "support_slip_weight": SUPPORT_SLIP_WEIGHT,
                                 "excess_tilt_limit_deg": math.degrees(EXCESS_TILT_LIMIT_RAD),
                                 "excess_tilt_scale_deg": math.degrees(EXCESS_TILT_SCALE_RAD),
                                 "excess_tilt_weight": EXCESS_TILT_WEIGHT, "first_arrival_bonus": "10-5*elapsed_fraction", "racket_ground_force_n": 2., "racket_contact_terminates": False, "reward_terms": env.reward_names, "runner": cfg})
    runner = OnPolicyRunner(env, cfg, log_dir=str(args.output / "ppo"), device=env.device)
    if args.resume_checkpoint:
        runner.load(str(args.resume_checkpoint), load_optimizer=args.resume_optimizer, map_location=env.device)
    if not args.evaluate_checkpoint:
        if args.resume_checkpoint:
            runner.current_learning_iteration += 1
        stand.perturb = True
        print("WHOLEBODY_PPO_START", env.num_envs, args.updates, args.seed, "from", runner.current_learning_iteration, flush=True)
        ck=torch.load(str(args.resume_checkpoint),map_location="cpu",weights_only=False)
        assert runner.current_learning_iteration == ck["iter"]+1
        assert all(torch.equal(v.cpu(),ck["model_state_dict"][k]) for k,v in runner.alg.policy.state_dict().items())
        print("RESUME_STATE_VERIFIED",ck["iter"],flush=True)
        runner.learn(args.updates)
        runner.save(str(args.output/"ppo"/f"model_{runner.current_learning_iteration}.pt"))
    policy = runner.get_inference_policy(device=env.device)
    stand.perturb = False
    # Report both the training distribution and the original fixed benchmark.
    wide = evaluate(env, policy, args.evaluation_seed)
    write_json("evaluation_3m.json",wide)
    for i,label in enumerate(("short10","short15","short20","short25","short30"),1):
        env.eval_bin=i
        write_json(f"evaluation_3m_{label}.json",evaluate(env,policy,args.evaluation_seed))
    env.eval_bin=0
    env.bounds = stand.tensor([0.,.15,.5,1.,1.5,2.])
    env.cut = stand.tensor([.1,.4,.75,.95])
    result = evaluate(env, policy, args.evaluation_seed)
    write_json("evaluation.json", result)
    print("WHOLEBODY_EVAL", result, flush=True)
