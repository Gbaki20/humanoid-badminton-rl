from pathlib import Path
import json,torch
CONFIG=dict(edges=[.5,1.,1.5,2.,2.5],initial=[.2,.4,.3,.1],floor=[.2,.1,.1,.05],
            interval=50,min_count=200,blend=.25,threshold_m=.35,
            score="4*p*(1-p) * clamp((.20-fall)/.10,0,1), p=within35_at_eta")
LABELS=['0p5_1','1_1p5','1p5_2','2_2p5']

def redistribute(old,stats):
    if any(n<CONFIG['min_count'] for n,_,_ in stats):return old[:]
    scores=[]
    for n,h,f in stats[1:]:
        p=h/n
        scores.append(4*p*(1-p)*max(0.,min(1.,(.20-f/n)/.10)))
    total=sum(scores)
    if total<1e-9:return old[:]
    floors=CONFIG['floor']
    target=[.2]+[lo+(1-sum(floors))*s/total for lo,s in zip(floors[1:],scores)]
    return [.2]+[a+CONFIG['blend']*(b-a) for a,b in zip(old[1:],target[1:])]

class Schedule:
    def __init__(self,ref):
        self.prob=CONFIG['initial'][:]
        self.stats=[[0,0,0] for _ in self.prob]
        self.ticks=0
        self.cdf=ref.new_tensor(self.prob).cumsum(0)[:-1]
        self.edges=ref.new_tensor(CONFIG['edges'][1:-1])
    def sample(self,u,fraction):
        return .5+.5*(torch.searchsorted(self.cdf.contiguous(),u.contiguous(),right=True)+fraction)
    def update(self,rows,step,writer,folder):
        if rows is not None:
            group=torch.bucketize(rows[:,1].contiguous(),self.edges,right=True)
            sums=torch.stack([torch.ones_like(rows[:,1]),rows[:,3],rows[:,2]],1)
            batch=(torch.nn.functional.one_hot(group,4).float().T@sums).round().long().tolist()
            for i,(n,h,f) in enumerate(batch):
                prefix='MoveSpeed/'+LABELS[i]+'/'
                writer.add_scalar(prefix+'count',n,step)
                if n:
                    writer.add_scalar(prefix+'within35_at_eta',h/n,step)
                    writer.add_scalar(prefix+'fell',f/n,step)
                self.stats[i]=[a+b for a,b in zip(self.stats[i],batch[i])]
        self.ticks+=1
        if self.ticks==CONFIG['interval']:
            before=self.prob
            self.prob=redistribute(before,self.stats)
            print('MOVE_CURRICULUM',step,self.stats,before,self.prob,flush=True)
            self.cdf.copy_(self.cdf.new_tensor(self.prob).cumsum(0)[:-1])
            self.stats=[[0,0,0] for _ in self.prob]
            self.ticks=0
        for label,p in zip(LABELS,self.prob):
            writer.add_scalar('MoveSpeed/'+label+'/next_probability',p,step)
        if step%25==0 or self.ticks==0:
            path=Path(folder).parent/('curriculum_%d.json'%step)
            path.write_text(json.dumps(dict(step=step,prob=self.prob,ticks=self.ticks,stats=self.stats)))
    def restore(self,ck):
        path=Path(ck).parents[1]/('curriculum_'+Path(ck).stem.split('_')[-1]+'.json')
        if path.exists():
            data=json.loads(path.read_text())
            self.prob,self.stats,self.ticks=data['prob'],data['stats'],data['ticks']
            self.cdf.copy_(self.cdf.new_tensor(self.prob).cumsum(0)[:-1])
