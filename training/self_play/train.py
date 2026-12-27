from isaaclab.app import AppLauncher
import argparse
parser=argparse.ArgumentParser()
AppLauncher.add_app_launcher_args(parser)
app=AppLauncher(parser.parse_args()).app
import torch, json,os
from tensordict import TensorDict
from badmintonlab_game.tasks.manager_based.badmintonlab_game.dual_agent_env import DualAgentBadmintonEnv
from badmintonlab_game.tasks.manager_based.badmintonlab_game.dual_agent_env_cfg import DualAgentBadmintonEnvCfg
from dynamic_runner import DynamicRunner
import adapter as A
c=DualAgentBadmintonEnvCfg()
evaluating = __name__ != "__main__"
c.scene.num_envs=64 if evaluating else 1024;c.sim.device='cuda:0';c.seed=2063 if evaluating else 144
torch.manual_seed(144)
A.setup(c)
class Court(DualAgentBadmintonEnv):
 def step(self,a):
  self.age+=1
  self.contact.zero_();self.cross.zero_()
  return super().step(a)
 def _update_rally_result(self):
  super()._update_rally_result()
  if self._sim_step_counter%self.cfg.decimation==0:
   self.contact.copy_(self.just_hit)
   self.count+=self.just_hit.long().sum(1)
   self.passed &= ~self.just_hit.any(1)
   pos=self.curr_shuttle_pos_w-self.scene.env_origins
   self.cross.copy_((self.last_hitter>=0)&~self.passed&~self.rally_resolved&((pos[:,0]-self.cfg.court.net_x)*(1-2*self.last_hitter)>0))
   self.passed |= self.cross
   self.total+=self.cross.long()
   self.fell.zero_()
   for r in self.bots:
    self.fell |= (r.data.root_pos_w[:,2]-self.scene.env_origins[:,2]<.39)|(r.data.projected_gravity_b[:,2]>-.6)
   self.rally_resolved |= self.fell|(self.age>=600)
 def _reset_idx(self,ids):
  if hasattr(self,'age'):
   self.finished=torch.stack((self.count,self.total,self.age,self.fell.long()),1)
   self.count[ids]=0;self.total[ids]=0;self.age[ids]=0;self.passed[ids]=False
  super()._reset_idx(ids)
s=Court(c)
s.bots=[s.scene[f'robot_{i}'] for i in range(2)]
s.age=torch.zeros_like(s.next_hitter)
s.count=s.age.clone();s.total=s.age.clone()
s.contact=torch.zeros_like(s.just_hit)
s.cross=torch.zeros_like(s.rally_resolved);s.passed=s.cross.clone();s.fell=s.cross.clone()
s.reset(seed=c.seed)
class Env:
 device=s.device;cfg=c;num_envs=2*s.num_envs;num_actions=23;max_episode_length=600
 def __init__(self):
  self.players=[A.Agent(s,i) for i in range(2)]
  self.obs=self.read(s.age==0)
 def read(self,new):
  x=torch.cat([p.observe(new) for p in self.players])
  assert x.shape==(self.num_envs,245)
  return TensorDict({'policy':x},batch_size=[self.num_envs])
 @property
 def episode_length_buf(self):return s.age.repeat(2)
 def get_observations(self):return self.obs
 def step(self,a):
  raw=torch.cat([p.act(ai) for p,ai in zip(self.players,a.chunk(2))],1)
  _,info=s.step(raw)
  done=info['rally_resolved']
  valid=s.contact.any(1)&~info['double_hit_fault']&~info['serve_height_fault']
  team=2.*valid+3.*s.cross-3.*s.fell.float()
  self.obs=self.read(done)
  # Shape only the receiver's last 200ms, with actual shuttle and sweet spot.
  bonus=[]
  for p in self.players:
   dist=(p.r.data.body_link_pos_w[:,p.b]-s.scene['shuttle'].data.root_pos_w).norm(dim=1)
   bonus.append(.08*torch.exp(-(dist/.32).square())*(s.next_hitter==p.i)*(p.left.abs()<=10)*~done)
  extras={}
  if done.any():
   h,n,t,f=s.finished[done].float().T
   extras['log']={'Rally/hits':h,'Rally/over_net':n,'Rally/three_hits':(h>=3).float(),'Rally/five_hits':(h>=5).float(),'Rally/three_crossings':(n>=3).float(),'Rally/fell':f,'Rally/duration_s':t*.02}
  return self.obs,team.repeat(2)+torch.cat(bonus),done.repeat(2),extras
env=Env()
cfg=A.cfg['runner']
cfg.update(device=s.device,experiment_name='demo_rally',save_interval=10,max_iterations=100)
cfg['algorithm'].update(learning_rate=3e-5,schedule='fixed',entropy_coef=.0005)
A.cfg.update(runner=cfg,checkpoint_start=str(A.ck),courts=s.num_envs,updates=100,episode_s=12,max_shots=None,reward_terms={'team_hit':2,'team_cross':3,'team_fall':-3,'personal_sweet':.08})
if not evaluating:
    (A.out/'config.json').write_text(json.dumps({k:A.cfg[k] for k in ['runner','checkpoint_start','courts','updates','episode_s','max_shots','reward_terms','virtual','real','input','actions']}|{'task':'actual shared rally, no bank; real and virtual fields inherited for adapter geometry only'},indent=2))
    runner=DynamicRunner(env,cfg,str(A.out/'ppo'),device=s.device)
    runner.load(str(A.ck),load_optimizer=False,map_location=s.device)
    runner.current_learning_iteration=1
    print('START_RALLY',s.num_envs,env.obs['policy'].shape,A.ck,flush=True)
    runner.learn(100)
    print('COMPLETE',flush=True)
    s.close();app.close()
