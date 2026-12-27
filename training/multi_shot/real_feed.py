import torch,numpy as np
import corner
def predict(p,v,dt,sim):
 p=p.copy();v=v.copy()
 eta=np.zeros(len(p)); hit=p.copy();net=eta.copy()
 for k in range(round(2.5/dt)):
  old=p.copy()
  v+=dt*(np.array([0.,0.,sim.cfg.gravity_z])-sim._drag_k/sim._mass*np.linalg.norm(v,axis=1,keepdims=True)*v)
  p+=dt*v
  crossed=(old[:,0]>0)&(p[:,0]<=0)
  net[crossed]=p[crossed,2]
  mask=(old[:,2]>.90)&(p[:,2]<=.90)
  f=(old[mask,2]-.90)/(old[mask,2]-p[mask,2])
  hit[mask]=old[mask]+f[:,None]*(p[mask]-old[mask])
  eta[mask]=(k+f)*dt
 return hit,eta,net


def bank(sim,seed,n):
 rng=np.random.default_rng(seed)
 p=rng.uniform([.8,-1.8,1.1],[2.6,1.8,1.8],(n,3))
 v=rng.uniform([-14,-3.5,3.5],[-6,3.5,9.],(n,3))
 h,t,z=predict(p,v,.002,sim)
 keep=(z>1.75)&(t>1.)&(t<1.95)&(abs(h[:,0]+3.3)<.6)&(abs(h[:,1])<1.3)
 p,v=p[keep],v[keep]
 h,t,z=predict(p,v,sim.physics_dt,sim)
 assert t.min()>.95 and z.min()>1.65
 return np.column_stack([p,v,h,t])
def install(env):
 env.bank=env.reference.new_tensor(np.load(Path(__file__).with_name("paired.npz"))["train"])
 env.start_xy=env.reference.new_zeros((env.num_envs,2))
 env.testbank=env.reference.new_tensor(np.load(Path(__file__).with_name("paired.npz"))["test"])
 assert abs(env.sim.physics_dt-.001)<1e-7
 sim=env.sim
 sim.pair_over=torch.zeros_like(sim.rally_resolved)
 sim.landing_xy=torch.zeros_like(sim.curr_shuttle_pos_w[:,:2])
 sim.pair_in=torch.zeros_like(sim.rally_resolved)
 env.hit=sim.pair_in.clone()
 env.over=env.hit.clone()
 env.inside=env.hit.clone()
 env.pending_shot=env.hit.clone()
 env.launch=env.stand.zeros(3)
 env.capture_step=torch.zeros_like(env.episode_length_buf)
def draw(env,ids):
 b=env.testbank if env.evaluating else env.bank
 idx=torch.randint(len(b),(len(ids),),generator=env.strike_rng,device=env.device)
 return b[idx]

def feed(env,ids,start,x):
 sim=env.sim
 origin=sim.scene.env_origins[ids]
 pos=origin+x[:,:3]
 sim._shuttle.write_root_pose_to_sim(torch.cat((pos,x.new_tensor([1,0,0,0]).expand(len(ids),-1)),1),env_ids=ids)
 sim._shuttle.write_root_velocity_to_sim(torch.cat((x[:,3:6],torch.zeros_like(pos)),1),env_ids=ids)
 sim.prev_shuttle_pos_w[ids]=sim.curr_shuttle_pos_w[ids]=pos
 sim.last_hitter[ids]=torch.where(env.is_serve[ids],-1,1).to(sim.last_hitter.dtype)
 sim.next_hitter[ids]=0
 sim.rally_winner[ids]=-1
 for k in ("just_hit","rally_resolved","shuttle_landed","_in_contact","serve_height_fault","double_hit_fault","pair_in","pair_over"):
  getattr(sim,k)[ids]=False
 for a in (env.hit,env.over,env.inside,env.pending_shot,env.launch,env.capture_step):a[ids]=0
 choices=x[:,None,6:8]-env.xyz[None,:,30,:2]
 side=(choices-start[:,None]).norm(dim=2).argmin(1)
 goal=choices[torch.arange(len(ids),device=env.device),side]
 return goal,side,origin+x[:,6:9],x[:,9]

from pathlib import Path
from badmintonlab_game.assets.court import net_height_at_y
def rewards(env,failed):
 sim=env.sim
 import drill
 hit=sim.just_hit[:,0]&~env.hit&~drill.mask(env)
 env.hit|=hit
 env.capture_step[hit]=env.age[hit]
 over=sim.pair_over&~env.over&env.hit
 env.over|=over
 # Use first control boundary after separation. Never reward velocity after a fault.
 pending=env.pending_shot|hit
 shot=pending&(~sim._in_contact[:,0]|((env.age-env.capture_step)>=2))&~sim.rally_resolved
 env.pending_shot.copy_(pending & ~shot & ~sim.rally_resolved)
 vel=sim._shuttle.data.root_lin_vel_w
 env.launch[shot]=vel[shot]
 bonus=torch.zeros_like(vel[:,0])
 ix=shot.nonzero().flatten()
 if ix.numel():
  p=(sim._shuttle.data.root_pos_w[ix]-sim.scene.env_origins[ix])
  v=vel[ix].clone()
  c=sim.cfg.court
  found=torch.zeros_like(p[:,0],dtype=torch.bool)
  best=torch.zeros_like(p[:,0])
  x0=p[:,0].clone()
  floor=sim.cfg.shuttle_landing_detection_height
  alive=p[:,2]>floor
  landing=x0.clone()
  land_y=p[:,1].clone()
  for step in range(200):
   if step>=60 and step%10==0 and not alive.any():break
   a=sim._g_vec-sim._drag_k/sim._mass*v.norm(dim=1,keepdim=True)*v
   nxt=p+.025*(v+.0125*a)
   landed=alive&(nxt[:,2]<=floor)
   fz=((p[:,2]-floor)/(p[:,2]-nxt[:,2]).clamp_min(1e-7)).clamp(0,1)
   landing=torch.where(landed,torch.lerp(p[:,0],nxt[:,0],fz),landing)
   land_y=torch.where(landed,torch.lerp(p[:,1],nxt[:,1],fz),land_y)
   alive=alive&~landed
   mask=(step<60)&(p[:,0]<c.net_x)&(nxt[:,0]>=c.net_x)&~found
   f=((c.net_x-p[:,0])/(nxt[:,0]-p[:,0]).clamp_min(1e-6)).clamp(0,1)
   cross=p+f[:,None]*(nxt-p)
   score=(cross[:,2]/net_height_at_y(cross[:,1],c)).clamp(0,1)
   best=torch.where(mask&(cross[:,1].abs()<=c.doubles_half_width),score,best)
   found|=mask
   p=nxt;v=v+.025*a
  bonus[ix]=best
  width=c.singles_half_width if c.use_singles_bounds else c.doubles_half_width
  env.predicted[ix]=(~alive)&(landing>c.net_x)&(landing<=c.half_length)&(land_y.abs()<=width)
  sim.landing_xy[ix]=torch.stack((landing,land_y),1)
 inside=env.predicted&env.over&~env.inside&~sim.double_hit_fault
 env.inside|=inside
 return (3.*hit,3.*bonus,5.*over,5.*inside,corner.score(env,inside))
