import sys,os,json,gzip
from pathlib import Path
base=Path(os.environ['BASE'])
out=Path(os.environ['OUT'])
ck=Path(os.environ['CK'])
ref=json.loads((base/'ready8330-gap23.json').read_text())
cfg=json.loads((Path(os.environ['BASE_CONFIG'])).read_text())
log=[]
def init():
 global np,torch,inv,rot,mul,weights,qa
 import numpy as np,torch
 from isaaclab.utils.math import quat_apply as rot,quat_apply_inverse as inv,quat_mul as mul
 weights=torch.load(ck,map_location='cpu',weights_only=False)['model_state_dict']
 qa=np.stack([np.load(base/(name+'.npz'))['q_rad'] for name in ('forehand','backhand')])
def reset(env,env_ids,side):
 r=env.scene[f'robot_{side}']
 assert list(r.joint_names)==ref['joint_names']
 a=r.data.default_root_state[env_ids].clone()
 q=a.new_tensor(ref['q'])[None].expand(len(env_ids),-1)
 a[:,:3]=env.scene.env_origins[env_ids]+a.new_tensor([-2.70,.69,ref['height']])
 a[:,3:7]=a.new_tensor(ref['quat'])
 if side:
  a[:,:2]=2*env.scene.env_origins[env_ids,:2]-a[:,:2]
  a[:,3:7]=mul(a.new_tensor([[0.,0.,0.,1.]]).expand(len(env_ids),4),a[:,3:7])
 a[:,7:]=0
 r.write_root_state_to_sim(a,env_ids=env_ids)
 r.write_joint_state_to_sim(q,torch.zeros_like(q),env_ids=env_ids)
def setup(c):
 init()
 from isaaclab.managers import EventTermCfg
 for i in range(2):
  for name in ['root','joints']:
   setattr(c.events,f'reset_player_{i}_{name}',None)
  setattr(c.events,f'custom_start_{i}',EventTermCfg(func=reset,mode='reset',params={'side':i}))
class Agent:
 def __init__(self,e,i):
  self.e=e;self.i=i;self.r=r=e.scene[f'robot_{i}'];self.term=e.action_manager.get_term(f'player_{i}')
  self.b=r.body_names.index('racket_sweet_spot');self.l=r.body_names.index('racket_link')
  self.f=[r.body_names.index(n) for n in ['left_foot_link','right_foot_link']]
  self.t=t=r.data.joint_pos.new_tensor
  self.ref=t(ref['q'])[None];self.scale=t([.38 if any(k in n for k in ('Hip','Knee','Ankle')) else .22 for n in r.joint_names])
  self.qa=t(qa);self.off=t(cfg['virtual']['xy_offsets']);self.flip=t([[1.,1.,1.]]) if not i else t([[-1.,-1.,1.]])
  self.w={k:v.to(e.device) for k,v in weights.items()}
  from isaacsim.core.utils.stage import get_current_stage
  ground=[str(p.GetPath()) for p in get_current_stage().Traverse() if str(p.GetPath()).startswith('/World/ground/') and p.GetTypeName()=='Plane']
  assert ground
  self.views=[e.sim.physics_sim_view.create_rigid_contact_view(f'/World/envs/env_*/Robot{i}/{n}',filter_patterns=ground,max_contact_data_count=16*e.num_envs) for n in ('left_foot_link','right_foot_link')]
  self.mass=r.root_physx_view.get_masses()[0].sum().to(e.device)*-e.cfg.gravity_z
  self.n=e.num_envs
  self.prev=torch.zeros_like(r.data.joint_pos)
  self.hist=t(np.zeros((self.n,2,69)))
  self.load=t(np.zeros((self.n,2)))
  self.goal=e.scene.env_origins.clone()
  self.strike=self.goal.clone()
  self.dist=self.goal[:,0].clone()
  self.left=torch.full((self.n,),-31,device=e.device,dtype=torch.long)
  self.steps=torch.ones_like(self.left)
  self.side=torch.zeros_like(self.left)
  self.home=torch.full_like(self.left,9999)
  self.axis=t([[1.,0.,0.]]).expand(self.n,3)
  self.corner=t(cfg['real']['corner']['xy_m'][2]).expand(self.n,2)
 def observe(self,new):
  e=self.e;d=self.r.data;t=self.t;q=d.root_quat_w;o=e.scene.env_origins;root=d.root_pos_w
  sweet=d.body_link_pos_w[:,self.b];axis=self.axis
  feet=(d.body_link_pos_w[:,self.f]+rot(d.body_link_quat_w[:,self.f],t([[[.0101079,0.,-.0432508]]]).expand(self.n,2,3))).mean(1)
  force=torch.stack([v.get_contact_force_matrix(dt=e.physics_dt)[...,2].sum(1) for v in self.views],1)
  self.load.lerp_((force/self.mass).clamp(0.,2.),.35)
  self.load[new]=0;self.prev[new]=0;self.dist[new]=0;self.steps[new]=1;self.left[new]=-31;self.home[new]=9999
  self.goal[new]=root[new];self.goal[new,2]=o[new,2]+ref['height']
  self.strike[new]=self.goal[new]+self.flip*t([[.12,-.806,0.]])
  self.strike[new,2]=o[new,2]+.90
  own=e.contact[:,self.i]&~new
  self.home[own]=10
  home=self.home<=0
  self.goal[home,:2]=o[home,:2]+self.flip[:,:2]*t([[-.5*e.cfg.court.half_length,0.]])
  ix=((e.next_hitter==self.i)&(new|e.contact[:,1-self.i])).nonzero().flatten()
  if ix.numel():
   self.home[ix]=9999
   p=(e.scene['shuttle'].data.root_pos_w[ix]-o[ix])*self.flip
   v=e.scene['shuttle'].data.root_lin_vel_w[ix]*self.flip
   hit,steps=forecast(p,v,e.cfg.gravity_z,e.cfg.shuttle_drag_k/e.cfg.shuttle_mass)
   self.strike[ix]=o[ix]+hit*self.flip
   choices=hit[:,None,:2]-self.off
   ds=(choices-((feet[ix]-o[ix])*self.flip)[:,None,:2]).norm(dim=2)
   idx=ds.argmin(1);j=torch.arange(len(ix),device=e.device)
   self.side[ix]=idx;self.dist[ix]=ds[j,idx]
   self.goal[ix,:2]=o[ix,:2]+choices[j,idx]*self.flip[:,:2]
   self.steps[ix]=steps;self.left[ix]=steps
  cur=torch.cat([d.joint_pos-self.ref,.1*d.joint_vel,self.prev],1)
  self.hist[new]=cur[new,None,:]
  head=(rot(q,axis)*self.flip)[:,:2];head=head/head.norm(dim=1,keepdim=True).clamp_min(1e-6)
  normal=rot(d.body_link_quat_w[:,self.l],axis)
  self.cur=cur
  return torch.cat([cur,d.projected_gravity_b,d.root_lin_vel_b,.25*d.root_ang_vel_b,inv(q,self.goal-root),self.load,head,self.dist[:,None],(self.left/self.steps).clamp_min(0)[:,None],self.hist.flatten(1),inv(q,self.strike-root),inv(q,self.strike-sweet),inv(q,sweet-root),inv(q,normal),.2*inv(q,d.body_link_lin_vel_w[:,self.b]),(.02*self.left).clamp_min(-.6)[:,None],self.corner,((root-o)*self.flip)[:,:2]],1)
 def act(self,a):
  self.prev=a=a.clamp(-10,10)
  self.hist=torch.stack([self.cur,self.hist[:,0]],1)
  self.home-=1;self.left-=1
  lo,hi=self.r.data.joint_pos_limits.unbind(-1)
  z=(self.ref+a*self.scale).clamp(lo,hi)
  ids=[2,6,10,14];m=((30-self.left.abs())/10.).clamp(0,1)[:,None]
  z[:,ids]=torch.lerp(z[:,ids],self.qa[self.side,(35-self.left).clamp(0,60)]+.3*a[:,ids].tanh(),m*m*(3-2*m)).clamp(lo[:,ids],hi[:,ids])
  return (z-self.term._offset)/self.term._scale

def forecast(p,v,g,k):
 # RK2, sample downward crossing of the strike plane.
 a=p.new_tensor([0.,0.,g]);dt=.02
 steps=torch.zeros_like(p[:,0],dtype=torch.long);hit=p.clone()
 for j in range(160):
  mid=v+(.5*dt)*(a-k*v.norm(dim=1,keepdim=True)*v)
  nxt=p+dt*mid
  sel=(steps==0)&(nxt[:,2]<=.9)&(mid[:,2]<0)
  frac=((p[:,2]-.9)/(p[:,2]-nxt[:,2]).clamp_min(1e-6)).clamp(0,1)
  hit=torch.where(sel[:,None],p+dt*mid*frac[:,None],hit)
  steps=torch.where(sel,(j+frac).round().long().clamp_min(1),steps)
  v=v+dt*(a-k*mid.norm(dim=1,keepdim=True)*mid);p=nxt
  if j%15==14 and bool((steps>0).all()):break
 return hit,steps.clamp_min(1)
