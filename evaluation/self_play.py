from train import torch, os, json, A, DynamicRunner, env, cfg, s, app
from torch.utils.tensorboard import SummaryWriter
model=os.environ['MODEL']
runner=DynamicRunner(env,cfg,None,device=s.device)
runner.load(model,load_optimizer=False,map_location=s.device)
policy=runner.get_inference_policy(device=s.device)
with torch.inference_mode():
 alive=s.age==0
 rows=torch.zeros((s.num_envs,4),device=s.device,dtype=torch.long)
 server=s.next_hitter.clone()
 for j in range(601):
  obs,_,done,_=env.step(policy(env.obs))
  end=alive&done[:s.num_envs].bool()
  if end.any():rows[end]=s.finished[end]
  alive &= ~end
  if not alive.any():break
 assert not alive.any()
 h,n,t,f=rows.float().T
 metrics={'hits':h.mean(),'crossings':n.mean(),'three_hits':(h>=3).float().mean(),'three_crossings':(n>=3).float().mean(),'max_hits':h.max(),'fell':f.mean()}
 num=int(os.environ['NUM'])
 summary={k:v.item() for k,v in metrics.items()}
 print('RESULT',num,summary,flush=True)
 (A.out/f'eval_{num}.json').write_text(json.dumps(dict(seed=2063,n=len(rows),checkpoint=model,rows=rows.tolist(),servers=server.tolist(),metrics=summary)))
 with SummaryWriter(str(A.out/'ppo'/'deterministic')) as w:
  for k,v in summary.items():w.add_scalar('Demo/'+k,v,num)
s.close();app.close()
