"""Standalone extract of the J81 coarse encoder and geometric search.

No dataset, checkpoint, server path, evaluator or training launcher required.
Optical -> SAR coordinates are in units of the original 512 px crop.
"""
import math

import torch
from torch import nn
from torch.nn import functional as f

SIDE = 32


def pixel_grid(size, device):
    coords = (torch.arange(size, device=device, dtype=torch.float32) + .5) * 512 / size - .5
    y, x = torch.meshgrid(coords, coords, indexing="ij")
    return torch.stack((x, y), 0)[None]


def conv(a, b, s=1):
    return nn.Sequential(nn.Conv2d(a,b,3,s,1,bias=False),nn.GroupNorm(8,b),nn.GELU())


@torch.no_grad()
def channels(x, sar):
    x=x.float()/255.
    if isinstance(sar,torch.Tensor):x=torch.where(sar[:,None,None,None],(6*x).log1p(),x)
    elif sar:x=(6*x).log1p()
    smooth=lambda z,k:f.avg_pool2d(z,k,1,k//2,count_include_pad=False)
    a=[(x-x.mean((-2,-1),keepdim=True))/x.std((-2,-1),keepdim=True).clamp_min(.05)]
    for k in (3,7):
        y=smooth(x,k)
        dx=f.pad(y[:,:,:,2:]-y[:,:,:,:-2],(1,1,0,0),mode="replicate")
        dy=f.pad(y[:,:,2:]-y[:,:,:-2],(0,0,1,1),mode="replicate")
        v=dx.square()+dy.square()
        mag=(v+1e-10).sqrt()
        w=(mag/(smooth(mag,13)+.025)).clamp(max=3)
        z=torch.cat((w,w*(dx.square()-dy.square())/(v+1e-5),w*2*dx*dy/(v+1e-5)),1)
        a.append(z-smooth(z,17))
    return torch.cat(a,1)


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.entry=nn.ModuleList([conv(7,24,2),conv(7,24,2)])
        self.r1=nn.Sequential(conv(24,24),conv(24,24))
        self.down=conv(24,48,2)
        self.r2=nn.Sequential(conv(48,48),conv(48,48))
        self.out=nn.Conv2d(48,32,1,bias=False)
        assert sum(p.numel() for p in self.parameters())==67248

    def desc(self,x,sar):
        x=channels(x,sar)
        if isinstance(sar,torch.Tensor):
            x=torch.where(sar[:,None,None,None],self.entry[1](x),self.entry[0](x))
        else:x=self.entry[int(sar)](x)
        x=self.down(x+self.r1(x))
        return f.normalize(self.out(x+self.r2(x)).float().flatten(2),dim=1)

    def forward(self,x,modes=None):
        m=(False,True) if modes is None else modes.unbind(-1)
        a,b=self.desc(x[:,0:1],m[0]),self.desc(x[:,1:2],m[1])
        return (a.transpose(1,2)@b).float()/.10


def move(th,q):
    rad=th[...,0]*math.pi/180
    c,s=th[...,1]*rad.cos(),th[...,1]*rad.sin()
    x,y=(q-255.5).unbind(-1)
    return torch.stack((c[...,None]*x+s[...,None]*y+th[...,2,None]+255.5,
                        -s[...,None]*x+c[...,None]*y+th[...,3,None]+255.5),-1)


def inverse(th):
    a,s,x,y=th.unbind(-1)
    rad=a*math.pi/180
    c,k=rad.cos()/s,rad.sin()/s
    return torch.stack((-a,1/s,-c*x+k*y,-k*x-c*y),-1)


class Geometry:
    def __init__(self,device):
        self.q=pixel_grid(SIDE,device)[0].permute(1,2,0).reshape(-1,2)
        i=torch.arange(SIDE**2,device=device).reshape(SIDE,SIDE)
        self.i8=i[2::4,2::4].flatten()
        self.i16=i[1::2,1::2].flatten()
        self.aim=torch.tensor([[64,64],[447,64],[64,447],[447,447]],device=device,dtype=torch.float32)
        v=lambda a,b,n:torch.linspace(a,b,n,device=device)
        self.coarse=torch.cartesian_prod(v(-25,25,11),v(.75,1.25,11),v(-88,88,23),v(-88,88,23))
        self.fine=torch.cartesian_prod(v(-2.5,2.5,5),v(-.025,.025,5),v(-8,8,5),v(-8,8,5))
        self.lo=self.coarse.amin(0);self.hi=self.coarse.amax(0)

    def prepared(self,log,i):
        return log[:,i].log_softmax(-1)+math.log(SIDE**2)

    def score(self,vol,theta,i):
        b,j,_=vol.shape
        target=move(theta,self.q[i])
        legal=((target>=7.5)&(target<=503.5)).all(-1)
        xy=(target+.5)/256-1
        col=f.grid_sample(vol.reshape(b*j,1,SIDE,SIDE),
            xy.transpose(1,2).reshape(b*j,1,-1,2),align_corners=False)[:,0,0]
        col=col.reshape(b,j,-1).transpose(1,2)
        overlap=legal.float().mean(-1)
        return (col.clamp_min(-8)*legal).sum(-1)/legal.sum(-1).clamp_min(1)-.5*(1-overlap),overlap>=.55

    @torch.no_grad()
    def search(self,log):
        v=self.prepared(log,self.i8)
        def scan(vol,grid,idx):
            out=[]
            for k in grid.split(512):
                g,m=self.score(vol,k[None],idx)
                out.append(g[0].masked_fill(~m[0],-1e5))
            return torch.cat(out)
        score=scan(v,self.coarse,self.i8)
        keep=[]
        for _ in range(4):
            ix=score.argmax()
            if float(score[ix])<=-1e4:break
            best=self.coarse[ix]
            keep.append(best)
            # 不把一片相邻高分格当成四个独立变换。
            diff=move(self.coarse,self.aim)-move(best,self.aim)
            score=score.masked_fill(diff.square().sum(-1).mean(-1)<18**2,-1e5)
        if not keep:return log.new_tensor([0.,1.,0.,0.]),False
        all_fine=(torch.stack(keep)[:,None]+self.fine[None]).reshape(-1,4).clamp(self.lo,self.hi)
        z=scan(self.prepared(log,self.i16),all_fine,self.i16)
        ix=z.argmax()
        return (all_fine[ix],True) if float(z[ix])>-1e4 else (keep[0],True)
