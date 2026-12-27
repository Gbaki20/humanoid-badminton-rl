import drill
import rally,stage_rewards
import real_feed,corner

"""Train whole-body sidesteps with the 8330 receive pose as the entry and exit state."""

import json
import numpy as np
import math
import os

import torch
from isaaclab.utils.math import quat_apply, quat_apply_inverse
from rsl_rl.runners import OnPolicyRunner
from tensordict import TensorDict

from train_sidestep_velocity import SidestepEnv
from train_serve20 import RslRlOnPolicyRunnerCfg, RslRlPpoActorCriticCfg, RslRlPpoAlgorithmCfg


import movement_stage as movement

PROGRESS_WEIGHT = 20.
NETWORK_OUTPUT_CLIP = 10.
FOOT_SPACING_WEIGHT = 25.
BALANCED_SECONDS_WEIGHT = .25
NO_PROGRESS_WINDOW_S = 1.5
PROGRESS_REFRESH_DISTANCE_M = .03
MAX_STEP_LENGTH_M = .60
STEP_TARGET_MARGIN_M = .05
STEP_EXCESS_WEIGHT = 250.
SUPPORT_SLIP_SPEED_MPS = .35
SUPPORT_SLIP_WEIGHT = 20.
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


def swing_terms(sweet, earlier, error, at, sustained):
    delta=sweet-earlier
    angle=math.radians(25.)
    speed=(delta[:,0]*math.cos(angle)+delta[:,2]*math.sin(angle))/.04
    reward=8.*at*(speed/8.).clamp(0.,1.)*torch.exp(-.5*(error/.20).square())
    active=at & (error<=.15) & (speed>3.+1e-6)
    return speed,reward,active,active & sustained


def sample_strike_xy(count,device,rng):
    u=torch.rand((count,2),device=device,generator=rng)
    return torch.stack((.50+.20*u[:,0],-.30-.20*u[:,1]),dim=1)


def prep_goal(strike):
    angle=math.radians(25.)
    return torch.stack((strike[:,0]-.25*math.cos(angle),strike[:,1],strike[:,2]-.25*math.sin(angle)),1)


def direction_terms(sweet, earlier, projected, error, at):
    speed=(sweet-earlier).norm(dim=1)/.04
    cosine=(projected/speed.clamp_min(1e-6)).clamp(-1.,1.)
    gate=(speed-.5).clamp(0.,1.)
    return cosine,2.*at*gate*cosine.clamp_min(0.)*torch.exp(-.5*(error/.20).square())


def prep_terms(strike,sweet,eta,failed,dt):
    target=prep_goal(strike)
    err2=(sweet-target).square().sum(1)
    reward=30.*dt*torch.exp(-.5*(((eta-.20)/.08).square()+err2/(.18**2)))*(~failed)
    return target,reward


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
        self.obs_dim = 245
        clips=[np.load(args.pose_json.parent/(name+".npz")) for name in ("forehand","backhand")]
        self.ids_arm=[self.robot.joint_names.index(k) for k in clips[0]["joint_names"]]
        assert self.ids_arm==[2,6,10,14]
        assert all(a["fps"]==50 and a["anchor_index"]==30 and a["q_rad"].shape==(61,4) and np.array_equal(a["joint_names"],clips[0]["joint_names"]) for a in clips)
        self.qa,self.va,self.xyz=[self.reference.new_tensor(np.stack([a[key] for a in clips])) for key in ["q_rad","dq_rad_s","sweet_trunk_m"]]
        self.side=torch.zeros_like(self.episode_length_buf,dtype=torch.long)

        self.arm_sign=self.reference.new_tensor([1.,-1.])
        self.track_sum=stand.zeros(1).flatten()
        self.strike=stand.zeros(3)
        self.xy_rng=torch.Generator(device=self.device).manual_seed(args.seed+30000)
        self.strike_rng=torch.Generator(device=self.device).manual_seed(args.seed+20000)
        self.arrived=torch.zeros_like(self.episode_length_buf,dtype=torch.bool)
        self.reward_names+=("virtual_window","virtual_at_eta","virtual_face","virtual_swing_speed","virtual_backswing","virtual_direction","virtual_trajectory","arm_pose","arm_velocity")
        self.prev_prep=stand.zeros(3)
        self.prep_sweet=stand.zeros(3)
        self.prep_error=stand.zeros(1).flatten()
        assert abs(self.dt-.02)<1e-6
        self.sweet_history=stand.zeros(6).view(self.num_envs,2,3)
        self.previous_action = stand.zeros(23)
        self.history = stand.zeros(2 * 69).view(self.num_envs, 2, 69)
        self.exit_hold = torch.zeros_like(self.episode_length_buf)
        self.first_ready_step = torch.full_like(self.exit_hold, -1)
        self.first_footfall_step = self.first_ready_step.clone()
        self.episode_steps = self.exit_hold.clone()
        self.time_bin = torch.zeros_like(self.exit_hold,dtype=torch.long)
        self.time_factors = stand.tensor([1.,.90,.85,.80])
        self.time_cut = stand.tensor([.20,.40,.70])
        self.time_rng = torch.Generator(device=self.device).manual_seed(args.seed+10000)
        self.eval_bin = 0
        self.timing_buffer = {}
        self.hit_foot_error = self.stand.zeros(1).flatten()
        self.eta_foot_error = self.stand.zeros(1).flatten()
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
        self.feed_eta = stand.zeros(1).flatten()
        self.initial_distance = stand.zeros(1).flatten()
        self.target_feet_xy = stand.zeros(4).view(self.num_envs, 2, 2)
        self.travel_direction = stand.zeros(2)
        real_feed.install(self)
        self.corner_rng=torch.Generator(device=self.device).manual_seed(args.seed+40000)
        self.corners=corner.targets(self.sim.cfg.court,self.reference)
        self.corner_id=torch.zeros_like(self.side)
        self.landing_target=stand.zeros(2)
        self.landing_error=stand.zeros(1).flatten()
        self.reward_names+=("approach_velocity","early_arrival","return_center","recovery","legal_hit","predicted_clearance","over_net","in_court","corner_placement")
        rally.install(self)
        import opening
        opening.install(self)
        drill.install(self)
        self.reward_sum = stand.zeros(len(self.reward_names))
        self.scale = self.reference.new_full((23,), .22)
        self.scale[self.leg] = .38
        self.ready_height = stand.poses[stand.pose_name][1]
        self.max_episode_length = round(32. / self.dt)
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
        movement.install(self)
        self.gap_lower = .65 * self.nominal_gap
        self.gap_upper = self.nominal_gap.new_tensor(.85)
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
        import opening
        virtual=drill.mask(self)[ids]
        real_ids=ids[~virtual]
        sample=self.reference.new_empty((len(ids),12))
        if real_ids.numel():
            sample[~virtual]=opening.mix(self,real_ids,rally.draw(self,real_ids))
        if virtual.any():
            self.is_serve[ids[virtual]]=False
            sample[virtual]=drill.draw(self,ids[virtual])
        self.shot_no[ids]=1
        self.good[ids]=self.recovered_count[ids]=0
        start=sample[:,10:12]
        self.start_xy[ids]=start
        self.stand.home_xy[ids]=self.sim.scene.env_origins[ids,:2]+start-self.nominal_center_offset
        self.stand.reset_indices(ids)
        self.index[ids]=self.misses[ids]=self.successes[ids]=self.strict_count[ids]=0
        self.new_goal(ids,start,sample)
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

    def new_goal(self,ids,start,sample):
        movement.reset(self,ids)
        self.predicted[ids]=self.recovered[ids]=False
        self.due[ids]=-1
        corner.reset(self,ids)
        target,side,strike,t=real_feed.feed(self,ids,start,sample)
        origins=self.sim.scene.env_origins[ids]
        self.goal[ids,:2]=origins[:,:2]+target
        self.goal[ids,2]=origins[:,2]+self.ready_height
        self.target_feet_xy[ids]=self.goal[ids,None,:2]+self.foot_offsets
        travel=target-start
        distance=travel.norm(dim=1)
        self.initial_distance[ids]=distance
        self.feed_eta[ids]=t
        self.hit_foot_error[ids]=-1.
        self.eta_foot_error[ids]=-1.
        self.travel_direction[ids]=travel/distance[:,None].clamp_min(1e-6)
        self.episode_steps[ids]=(t/self.dt).round().long()
        self.track_sum[ids]=0.
        self.prev_prep[ids]=0.
        self.prep_sweet[ids]=0.
        self.prep_error[ids]=-1.
        self.sweet_history[ids]=0.
        self.arrived[ids]=False
        self.side[ids]=side
        self.strike[ids]=strike
        self.exit_hold[ids]=self.strict_hold[ids]=self.age[ids]=0
        self.stalled[ids]=0
        self.best[ids]=float("inf")

    def get_observations(self):
        d = self.robot.data
        q = d.root_quat_w
        heading = quat_apply(q, self.stand.forward)[:, :2]
        heading /= heading.norm(dim=1, keepdim=True).clamp_min(1e-6)
        goal = quat_apply_inverse(q, movement.observe_goal(self) - d.root_pos_w)
        time = (1. - self.age / self.episode_steps.clamp_min(1)).clamp(0., 1.)
        current = torch.cat((self.proprioception(), d.projected_gravity_b, d.root_lin_vel_b,
                             .25 * d.root_ang_vel_b, goal, self.load, heading,
                             self.initial_distance[:, None], time[:, None]), 1)
        sweet=d.body_link_pos_w[:,self.stand.sweet_id]
        normal=quat_apply(d.body_link_quat_w[:,self.stand.racket_id],self.stand.forward)
        eta=(self.episode_steps-self.age).float()*self.dt
        extra=torch.cat([quat_apply_inverse(q,self.strike-d.root_pos_w),
                         quat_apply_inverse(q,self.strike-sweet),
                         quat_apply_inverse(q,sweet-d.root_pos_w),
                         quat_apply_inverse(q,normal),
                         .2*quat_apply_inverse(q,d.body_link_lin_vel_w[:,self.stand.sweet_id]),
                         eta[:,None].clamp_min(-.6)],1)
        return TensorDict({"policy": torch.cat((current, self.history.flatten(1),extra,self.landing_target,d.root_pos_w[:,:2]-self.sim.scene.env_origins[:,:2]), 1)}, batch_size=[self.num_envs])

    @torch.inference_mode()
    def step(self, actions):
        d = self.robot.data
        previous = self.proprioception()
        old_feet = self.foot_xy()
        step_goal = torch.where(movement.go_home(self)[:,None,None],self.center_feet,self.target_feet_xy)
        error_before = (old_feet - self.target_feet_xy).norm(dim=2).mean(1)
        self.progress_checkpoint_error.copy_(torch.where(self.episode_length_buf == 0, error_before,
                                                         self.progress_checkpoint_error))
        q_before = d.joint_pos.clone()
        dq_before = d.joint_vel.clone()
        action = actions.clamp(-NETWORK_OUTPUT_CLIP, NETWORK_OUTPUT_CLIP)
        limits = d.joint_pos_limits
        desired = (self.reference + action * self.scale).clamp(limits[..., 0], limits[..., 1])
        # 100 ms feed-forward lead only for PD, compare measured joints at unshifted time.
        ids=self.ids_arm
        left_cmd=self.episode_steps-self.age-1
        idx=(30-left_cmd+5).clamp(0,60).long()
        m=((30.-left_cmd.abs())/10.).clamp(0.,1.)
        blend=(m*m*(3.-2.*m))[:,None]
        guide=self.qa[self.side,idx]+.30*torch.tanh(action[:,ids])
        desired[:,ids]=torch.lerp(desired[:,ids],guide,blend).clamp(limits[:,ids,0],limits[:,ids,1])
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
                                                   step_goal, swing_or_landing)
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
        progress_reward=PROGRESS_WEIGHT*(error_before-error.mean(1))*(~self.hit)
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
        first=sustained & ~self.arrived & (self.age<=self.episode_steps)
        self.arrived|=sustained & (self.age<=self.episode_steps)
        self.successes+=first.long()
        had_hit=self.hit.clone()
        shot_rewards=real_feed.rewards(self,failed)
        self.hit_foot_error.copy_(torch.where(self.hit & ~had_hit,error.mean(1),self.hit_foot_error))
        self.eta_foot_error.copy_(torch.where(self.age==self.episode_steps,error.mean(1),self.eta_foot_error))
        end,success,timeout=rally.advance(self,failed)
        move=drill.mask(self)
        end=torch.where(move,failed|(self.age>=self.episode_steps),end)
        success=success & ~move
        timeout=timeout & ~move
        expired=end&~failed&~timeout
        again=success&(self.shot_no<5)
        next_ids=again.nonzero().flatten()
        if next_ids.numel():
            next_start=self.foot_xy()[next_ids].mean(1)-self.sim.scene.env_origins[next_ids,:2]
            next_ball,valid=rally.follow(self,next_ids,next_start)
            again[next_ids]=valid
            next_ids,next_start,next_ball=next_ids[valid],next_start[valid],next_ball[valid]
        done=end&~again
        self.good+=success.long()
        recovering=self.hit&((self.age-self.capture_step)>=10)&~failed
        omega=d.root_ang_vel_b[:,:2].square().sum(1)
        center_progress,recovery,home_dist=movement.home_rewards(
            self.center,old_feet.mean(1),feet[...,:2].mean(1),d.root_lin_vel_w[:,:2],
            omega,tilt,recovering,self.dt)
        self.recovered|=recovering&sustained
        self.recovered_count+=(end&self.recovered).long()
        pitch=torch.asin(d.projected_gravity_b[:,0].clamp(-1.,1.))
        upper_mse=(d.joint_pos[:,self.upper_ids]-self.upper_ref).abs().sub(.2).clamp_min(0.).square().mean(1)
        sweet_err=(d.body_link_pos_w[:,self.stand.sweet_id]-self.strike).norm(dim=1)
        normal=quat_apply(d.body_link_quat_w[:,self.stand.racket_id],self.stand.forward)
        alignment=((math.cos(math.pi/9)*normal[:,0]+math.sin(math.pi/9)*normal[:,2])*self.arm_sign[self.side]).clamp(-1.,1.)
        eta=(self.episode_steps-self.age).float()*self.dt
        # Ground-plane distance from live feet midpoint to target feet midpoint.
        delta_xy = (self.target_feet_xy - feet[..., :2]).mean(dim=1)
        remaining_m = delta_xy.norm(dim=1)
        unit_xy = delta_xy / remaining_m[:, None].clamp_min(1e-6)
        v_along = (d.root_lin_vel_w[:, :2] * unit_xy).sum(dim=1)
        v_required,approaching,approach_reward,early_reward=movement.speed_rewards(
            remaining_m,v_along,speed,eta,self.hit,failed,self.dt)
        movement.measure(self,had_hit,feet,contact,speed,eta,remaining_m,failed,home_dist,recovering)
        window=torch.exp(-.5*(eta/.12).square())*(~failed)
        near=torch.exp(-.5*(sweet_err/.30).square())
        at=(self.age==self.episode_steps) & ~failed
        precise=torch.exp(-.5*(sweet_err/.12).square())
        sweet=d.body_link_pos_w[:,self.stand.sweet_id]
        swing_speed,swing_reward,active,active_stable=swing_terms(sweet,self.sweet_history[:,0],sweet_err,at & (self.age>=3),sustained)
        left=(self.episode_steps-self.age).long()
        phase=(30-left).clamp(0,60)
        mask=(left.abs()<=30)&~failed
        w=torch.cos(math.pi*left.clamp(-30,30)/60.).square()*mask
        qe=(d.joint_pos[:,ids]-self.qa[self.side,phase]).square().mean(1)
        ve=(d.joint_vel[:,ids]-self.va[self.side,phase]).square().mean(1)
        pose_r=3.*self.dt*w*torch.exp(-.5*qe/.35**2)
        vel_r=.9*self.dt*w*torch.exp(-.5*ve/4.**2)
        local_prep=self.goal.new_tensor([[-.10,-.75,.20],[-.10,.45,.20]])[self.side]
        prep=d.root_pos_w+quat_apply(d.root_quat_w,local_prep)
        prep_reward=30.*self.dt*torch.exp(-.5*(((eta-.25)/.10).square()+((sweet-prep).norm(dim=1)/.15).square()))*(~failed)
        direction_cos,direction_reward=direction_terms(sweet,self.sweet_history[:,0],swing_speed,sweet_err,at & (self.age>=3))
        left=self.episode_steps-self.age
        sample=(left==12)&~failed
        midpoint=sweet
        midpoint_error=(sweet-prep).norm(dim=1)
        track_err=(sweet-self.strike-self.xyz[self.side,phase]+self.xyz[self.side,30]).norm(dim=1)
        track_reward=(1./11.)*torch.exp(-.5*(track_err/.25).square())*(left>=0)*(left<=10)*(~failed)
        self.track_sum.add_(track_err*((left>=0)&(left<=10)))
        self.prep_sweet.copy_(torch.where(sample[:,None],midpoint,self.prep_sweet))
        self.prep_error.copy_(torch.where(sample,midpoint_error,self.prep_error))
        self.prev_prep.copy_(prep)
        prep_ok=(self.prep_error>=0.)&(self.prep_error<=.15)
        both_points=at & prep_ok & (sweet_err<=.15)
        travel=sweet-self.prep_sweet
        travel_dir=travel[:,0]*math.cos(math.radians(25))+travel[:,2]*math.sin(math.radians(25))
        self.sweet_history[:,0].copy_(self.sweet_history[:,1])
        self.sweet_history[:,1].copy_(sweet)
        rewards=torch.stack((
            progress_reward,
            (10.-5.*self.age/self.episode_steps)*first*(~had_hit),
            -FOOT_SPACING_WEIGHT * self.dt * gap_excess,
            -STEP_EXCESS_WEIGHT * self.dt * step_excess.square().sum(1),
            -SUPPORT_SLIP_WEIGHT * self.dt * slip_overspeed.square().sum(1),
            -EXCESS_TILT_WEIGHT * self.dt * tilt_excess.square(),
            -2.3 * self.dt * (1. + d.projected_gravity_b[:, 2]).clamp_min(0.),
            -3. * self.dt * (.55 - height).clamp_min(0.),
            -.02 * self.dt * ((d.joint_pos - q_before) / .08).square().mean(1),
            -.02 * self.dt * (d.joint_vel - dq_before).square().mean(1),
            -8. * failed,
            stage_rewards.duration_s(contact,failed,self.dt),
            4*self.dt*torch.exp(-(error.mean(1)/.25).square())*(~had_hit),
            -2*self.dt*(1-cos),
            -3*self.sim.racket_seconds-.10*self.sim.racket_impulse,
            -6*self.dt*((-pitch-math.radians(5)).clamp_min(0.)/math.radians(15)).square(),
            torch.zeros_like(upper_mse),
            -.02*self.dt*d.joint_vel[:,self.upper_ids].square().mean(1),
            *stage_rewards.swing_guidance(
                had_hit,
                6.*self.dt*window*near,
                at*(6.*near+6.*precise),
                2.*at*near*alignment.clamp_min(0).square(),
                swing_reward, prep_reward, direction_reward, track_reward, pose_r, vel_r,
            ),
            approach_reward, early_reward, center_progress, recovery,*shot_rewards,
        ), 1)
        rewards=drill.reward(self,rewards,move,error.mean(1),at,remaining_m,v_along,eta,failed)
        self.history[:, 1].copy_(self.history[:, 0])
        self.history[:, 0].copy_(previous)
        self.previous_action.copy_(action)
        self.reward_sum += rewards
        result = {"swing_speed":swing_speed,"active":active,"active_stable":active_stable,"ready": self.arrived.clone(), "at_eta":at, "sweet_error":sweet_err,
                  "virtual_hit":at & (sweet_err<=.15), "virtual_stable":at & (sweet_err<=.15) & sustained, "reached_and_stood": self.first_ready_step >= 0,
                  "ready_within_1s": (self.first_ready_step >= 0) & (self.first_ready_step * self.dt <= 1.),
                  "footfall_within_1s": (self.first_footfall_step >= 0) & (self.first_footfall_step * self.dt <= 1.),
                  "arrival_s": self.first_ready_step * self.dt, "balanced_duration_s": self.balanced_duration.clone(),
                  "raw_feet_progress": self.net_feet_progress.clone(),
                  "max_step_length_m": self.max_step_length.clone(),
                  "max_step_excess_m": self.max_step_excess.clone(),
                  "support_foot_travel_m": self.support_foot_travel.clone(),
                  "max_tilt_deg": self.max_tilt_deg.clone(),
                  "initial_distance_m": self.initial_distance.clone(), "feet_error_m": error.mean(1),
                  "failure": failed, "stall_timeout": torch.zeros_like(failed), "racket_floor": racket_floor,
                  "racket_clearance_m": racket_clearance, "racket_ground_force_n": racket_force}
        extras = {"time_outs": timeout, "results": result}
        result.update(success_fraction=self.successes/(self.index+1),strict_fraction=self.strict_count/(self.index+1),
                      goals=(self.index+1).clone(),successes=self.successes.clone())
        extras["prep_metrics"]=torch.stack([self.prep_error,prep_ok.float(),travel_dir,both_points.float()],1)
        extras["goal_end"]=at | (failed & (left>=0))
        extras["goal_yaw"]=torch.rad2deg(cos.clamp(-1,1).acos())
        stats=torch.stack([self.hit,self.over,self.inside,failed,sustained&~failed,self.side,self.launch[:,0],self.launch[:,2],timeout,self.sim.double_hit_fault],1)
        extras["shot_end"]=end
        extras["sequence"]=torch.stack([self.shot_no.float(),self.good.float(),(self.good==5).float(),failed.float(),self.episode_length_buf*self.dt],1)
        extras["real"]=stats
        extras["distance_stats"]=torch.stack((self.initial_distance,self.hit_foot_error,self.eta_foot_error,self.corner_id.float(),self.landing_error),1)
        move_done=done&move
        real_done=done&~move
        end=end&~move
        timing_logs={}
        if not self.evaluating:
            approaching=approaching&~move
            real_at=at&~move
            timing_logs["Approach/actual_ms"]=v_along[approaching]
            timing_logs["Approach/target_ms"]=v_required[approaching]
            timing_logs["Approach/abs_error_ms"]=(v_along-v_required).abs()[approaching]
            attempts=real_at | (failed & (left>=0) & ~move)
            for idx,label in enumerate(("Forehand/","Backhand/")):
                chosen=self.side==idx
                valid=chosen&real_at
                attempt=chosen&attempts
                for key,val in [("reach15",result["virtual_hit"]),("stable15",result["virtual_stable"]),("active_hit_rate",active),("active_stable_rate",active_stable)]:
                    timing_logs[label+key]=val[attempt].float()
                for key,val in [("error_m",sweet_err),("swing_speed_ms",swing_speed),("face_error_deg",alignment.acos().rad2deg()),("arm_rmse_rad",qe.sqrt()),("velocity_rmse_rad_s",ve.sqrt())]:
                    timing_logs[label+key]=val[valid]
                timing_logs[label+"recovery_stable"]=(sustained & ~failed)[chosen & (left<0) & end & (expired|failed)].float()
            sampled=attempts & (self.prep_error>=0.)
            if sampled.any():
                timing_logs["Virtual/backswing_error_m"]=self.prep_error[sampled]
                timing_logs["Virtual/backswing_reach15"]=prep_ok[sampled].float()
            if attempts.any():
                timing_logs["Virtual/backswing_and_hit_rate"]=both_points[attempts].float()
                for key,val in [("reach15",result["virtual_hit"]),("stable15",result["virtual_stable"]),("reached_eta",real_at),("active_hit_rate",active),("active_stable_rate",active_stable)]:
                    timing_logs["Virtual/"+key]=val[attempts].float()
            if real_at.any():
                timing_logs["Virtual/trajectory_error_m"]=self.track_sum[real_at]/11.
                timing_logs["Virtual/direction_cos"]=direction_cos[real_at]
                timing_logs["Virtual/swing_travel_m"]=travel_dir[real_at]
                timing_logs["Virtual/swing_speed_ms"]=swing_speed[real_at]
                reached=result["virtual_hit"] & ~move
                if reached.any():
                    timing_logs["Virtual/swing_speed_when_reached_ms"]=swing_speed[reached]
                timing_logs["Virtual/error_m"]=sweet_err[real_at]
                timing_logs["Virtual/feet_ready_at_eta"]=sustained[real_at].float()
                timing_logs["Virtual/face_alignment"]=alignment[real_at]
            fixed=(self.start_xy[:,0]==-3.4)&(self.start_xy[:,1]==0.)
            for label,sel in [("FixedStart/",end&fixed),("RandomStart/",end&~fixed),("Real/",end),("Forehand/",end&(self.side==0)),("Backhand/",end&(self.side==1))]:
                for j,k in enumerate(["legal_hit","over_net","in_court","fall","end_stable","backhand_fraction","launch_forward_ms","launch_up_ms","timeout","double_hit"]):
                    timing_logs[label+k]=stats[sel&self.hit if j in (6,7) else sel,j]

        if real_done.any():
            logs = {f"Reward/{name}": self.reward_sum[real_done, i].mean() for i, name in enumerate(self.reward_names)}
            logs["Reward/total"]=self.reward_sum[real_done].sum(1).mean()
            logs.update({f"WholeBody/{name}": values[real_done].float() for name, values in result.items() if name != "arrival_s"})
            arrivals = real_done & result["reached_and_stood"]
            if arrivals.any():
                logs["WholeBody/arrival_s_given_reached"] = result["arrival_s"][arrivals]
            extras["log"] = logs
            for i,k in enumerate(("attempted","successful","completed_5","fell","duration_s")):
                logs["Sequence/"+k]=extras["sequence"][real_done,i]
            logs["Sequence/upright_total_s"]=self.balanced_duration[real_done]
            logs["Sequence/no_feasible_feed"]=(success&(self.shot_no<5))[real_done].float()
            for i in range(1,6):
                logs[f"Sequence/shot_{i}/reached"]=(self.shot_no[real_done]>=i).float()
        if move_done.any():
            # Keep ETA independent of real-shot logging. Early failures count as misses.
            rows=torch.stack((self.initial_distance,self.initial_distance/self.feed_eta.clamp_min(.001),
                  failed,at&(error.mean(1)<=.35),self.reward_sum.sum(1),error.mean(1),speed,self.walk_stats[:,1]),1)
            extras.setdefault("log",{})["_drill_rows"]=rows[move_done]
        if end.any() and not self.evaluating:
            logs=extras.setdefault("log",{})
            logs["_opening_rows"]=torch.stack((self.is_serve,self.shot_no==1,self.hit,self.over,self.inside,failed,success,self.sim.serve_height_fault,self.sim.double_hit_fault,self.initial_distance,self.feed_eta,self.arrived),1)[end].float()
            logs["_movement_rows"]=torch.cat((self.initial_distance[end,None],self.episode_steps[end,None].float(),self.walk_stats[end]),1)
            logs["_distance_rows"]=torch.cat((stats[end],extras["distance_stats"][end]),1)
            timing_logs["Sequence/recovery_rate"]=self.recovered[end&self.hit].float()
            for i in range(1,6):
                timing_logs[f"Sequence/shot_{i}/success_given_reached"]=success[end&(self.shot_no==i)].float()
        if next_ids.numel():
            self.is_serve[next_ids]=False
            self.shot_no[next_ids]+=1
            self.index[next_ids]+=1
            self.new_goal(next_ids,next_start,next_ball)
            self.sim.scene.write_data_to_sim()
            self.sim.sim.forward()
        if done.any():
            self.reset_indices(done.nonzero().flatten())
        # Keep every finished goal, flush alongside the usual episode metrics.
        for name,values in timing_logs.items():
            if values.numel():self.timing_buffer.setdefault(name,[]).append(values)
        if "log" in extras and self.timing_buffer:
            extras["log"].update({name:torch.cat(vals) for name,vals in self.timing_buffer.items()})
            self.timing_buffer.clear()
        return self.get_observations(), rewards.sum(1), done, extras


@torch.inference_mode()
def evaluate(env, policy, seed):
    env.evaluating=True
    env.strike_rng.manual_seed(seed+20000)
    env.corner_rng.manual_seed(seed+40000)
    env.rng5.manual_seed(seed+50000)
    obs=env.reset(seed)
    seq=[]
    alive=torch.ones_like(env.hit)
    rows=[]
    for _ in range(1600):
        obs,_,done,info=env.step(policy(obs))
        rows.append(torch.cat((info["real"],info["distance_stats"]),1)[alive&info["shot_end"]])
        seq.append(info["sequence"][alive&done])
        alive &= ~done
        if not alive.any():break
    assert not alive.any()
    x=torch.cat(rows)
    from distance_metrics import summarize
    q=torch.cat(seq)
    assert len(q)==env.num_envs and int(q[:,0].sum())==len(x)
    return dict(sequence=dict(zip(["attempted","successful","completed_5","fell","duration_s"],q.mean(0).tolist())),episodes=len(q),distance={k:v.item() for k,v in summarize(x).items()},seed=seed,n=len(x),legal_hit=x[:,0].mean().item(),over_net=x[:,1].mean().item(),in_court=x[:,2].mean().item(),fall=x[:,3].mean().item(),end_stable=x[:,4].mean().item(),timeout=x[:,8].mean().item())


def run(stand, args, ground, write_json, has_fallen):
    torch.manual_seed(args.seed)
    env = WholeBodyMove(stand, args, ground, has_fallen)
    stand.perturb = False
    if args.resume_checkpoint: env.schedule.restore(args.resume_checkpoint)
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
    write_json("config.json", {"move_drill":drill.CONFIG,"opening":__import__("opening").CONFIG,"real":{"weights":[3,0,0,3,5,5,corner.WEIGHT],"caps":[15,8],"corner":{"xy_m":env.corners.tolist(),"sampling":"uniform once per feed","seed":args.seed+40000,"obs":"columns 242-243: court-local target XY in metres","scale_m":corner.SCALE_M,"event":"predicted in after actual crossing, exponential distance"},"progress":"disabled","launch_product":"disabled","swing_guidance":"through first contact inclusive, rearm on each new feed","prediction_dt":.025,"bank":"paired.npz + fast.npy (train only)","fast_mix":__import__("rally").TRAIN,"start_sampling":{"center":[-3.4,0],"fixed_probability":0.2,"random_half_width_m":1,"pair_seed":30144,"mixed_test_seed":32063,"train_n":40000,"test_n":3000,"mixed_test_n":15000,"method":"one fixed and four matched translated feeds per base trajectory, draw with replacement"},"base_bank_sampling":__import__("json").loads(__import__("pathlib").Path(__file__).with_name("sampling.json").read_text()),"self_xy_obs":"columns 244-245: live root XY minus court origin, metres","nominal_start_xy":[-3.4,0],"net":"official physics","selector":"nearest foot goal at launch, locked"},"virtual":{"source":str(args.resume_checkpoint),"mode":"real_pair_corner","templates":["forehand.npz","backhand.npz"],"equal_probability":False,"seed":args.seed+20000,"xy_offsets":env.xyz[:,30,:2].tolist(),"height":.90,"arm_ids":env.ids_arm,"lead_s":.10,"residual":".30*tanh(action)","pose_weight":3.,"pose_sigma":.35,"velocity_weight":.9,"velocity_sigma":4.,"window":"cos^2 over +/-0.6s","recovery":.60,"blend":"20 step full + 10 step smooth per side","preparation":"trunk relative -0.25s, sigma .10s/.15m","trajectory":"template last 11 frames max 1","face":"signed forward up 20deg","swing":"forward up 25deg, 3m/s active, 8m/s cap","reward_order":list(env.reward_names)},"input": env.obs_dim, "actions": env.num_actions, "courts": env.num_envs,
                               "posture":{"reference":"midreceive-frame0.json","upper_ids":env.upper_ids.tolist(),"upper_mse":0.,"upper_deadband_rad":.2,"upper_vel":.05,"contact_per_s":3.,"contact_per_Ns":.10,"backward_deg":5,"backward_scale_deg":15,"backward_weight":6.},
                               "updates": args.updates, "checkpoint_start": str(args.resume_checkpoint) if args.resume_checkpoint else "random", "training_seed": args.seed,
                               "eval_seed": args.evaluation_seed, "episode_s": "five shots; per shot timeout ETA+4; observe last hit for at least 1s", "control_dt": env.dt,
                               "target_bounds_xy_m": [env.lower.tolist(), env.upper.tolist()],
                               "start_bounds_xy_m": [[-4.4,-1.],[-2.4,1.]],
                               "spawn_target_sampling": "flight to descending 0.9m; see expand_depth.py and sampling.json",
                               "nominal_foot_offsets_xy_m": env.foot_offsets.tolist(),
                               "nominal_gap_m": float(env.nominal_gap),
                               "foot_spacing_window_m": [float(env.gap_lower), float(env.gap_upper)],
                               "ready_deadline_s": 1., "reset_pose": args.pose_json.name,
                               "reference_file": str(args.pose_json), "output_scales": {"leg": .38, "other": .22}, "network_output_clip": [-NETWORK_OUTPUT_CLIP, NETWORK_OUTPUT_CLIP],
                               "approach_velocity":{"weight_per_s":15.,"reserve_s":.40,"fade":"linear last 0.4s","stop_m":.20,"offset_m":.15,"min_time_s":.10,"cap_ms":3.,"shape":"positive_along_over_required_clipped_0_1","when":"pre-contact and ETA positive, not failed"},"upper_vel_weight":.02,"joint_velocity_change_weight":.02,
                                 "progress_weight": PROGRESS_WEIGHT, "foot_spacing_weight": FOOT_SPACING_WEIGHT,
                                 "duration_weight": 1., "recovery_per_s":5., "movement_stage":dict(movement.CONFIG,center_xy=[-.5*env.sim.cfg.court.half_length,0.],obs="walk goal changes only after 0.2s, next feed overrides",recovery="velocity vector tracks center, speed min(1.25,2*max(d-.25,0))"), "distance_prob":rally.PROB,"max_shots":5,"rally_seed":50144,"grace_s":[.2,.4], "progress_product": False, "revoke_progress_on_failure": False,
                                 "no_progress_window_s": NO_PROGRESS_WINDOW_S,
                                 "refresh_progress_distance_m": PROGRESS_REFRESH_DISTANCE_M,
                                 "max_step_length_m": MAX_STEP_LENGTH_M, "step_target_margin_m": STEP_TARGET_MARGIN_M,
                                 "step_excess_weight": STEP_EXCESS_WEIGHT,
                                 "support_slip_speed_mps": SUPPORT_SLIP_SPEED_MPS,
                                 "support_slip_weight": SUPPORT_SLIP_WEIGHT,
                                 "excess_tilt_limit_deg": math.degrees(EXCESS_TILT_LIMIT_RAD),
                                 "excess_tilt_scale_deg": math.degrees(EXCESS_TILT_SCALE_RAD),
                                 "excess_tilt_weight": EXCESS_TILT_WEIGHT, "first_arrival_bonus": "10-5*elapsed_fraction", "racket_ground_force_n": 2., "racket_contact_terminates": False, "reward_terms": env.reward_names, "runner": cfg})
    from dynamic_runner import DynamicRunner
    runner = DynamicRunner(env, cfg, log_dir=str(args.output / "ppo"), device=env.device)
    if args.resume_checkpoint:
        runner.load(str(args.resume_checkpoint), load_optimizer=args.resume_optimizer, map_location=env.device)
    if __import__('os').environ.get('DRILL_VERIFY')=='1':
        assert args.evaluate_checkpoint and args.resume_checkpoint.stem=='model_25139'
        with torch.inference_mode():
            policy=runner.get_inference_policy(device=env.device)
            obs=env.get_observations()
            count=[0,0]
            for _ in range(175):
                assert obs['policy'].shape==(env.num_envs,245)
                obs,r,done,info=env.step(policy(obs))
                assert torch.isfinite(r).all() and torch.isfinite(obs['policy']).all()
                logs=info.get('log',{})
                for j,key in enumerate(('_drill_rows','_opening_rows')):
                    count[j]+=len(logs.get(key,[]))
                assert not (env.hit & env.drill_mask).any()
                assert not (env.is_serve & env.drill_mask).any()
            assert min(count)>0,count
            env.evaluating=True
            env.reset(2063)
            assert not drill.mask(env).any()
            print('DRILL_VERIFIED',count,flush=True)
        return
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
        print("ACTUAL_UPDATES",runner.current_learning_iteration-ck["iter"],flush=True)
        runner.save(str(args.output/"ppo"/f"model_{runner.current_learning_iteration}.pt"))
    policy = runner.get_inference_policy(device=env.device)
    stand.perturb = False
    write_json("evaluation.json",evaluate(env,policy,args.evaluation_seed))
    from pathlib import Path as LocalPath
    with np.load(LocalPath(__file__).with_name("paired.npz")) as bank:
        env.testbank=env.return_test
        env.testbank_order=env.return_test_order
    write_json("evaluation_mixed.json",evaluate(env,policy,args.evaluation_seed))
