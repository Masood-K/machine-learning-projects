import subprocess,gzip,io,base64,json
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image,ImageDraw,ImageFont

torch.manual_seed(42)
torch.set_num_threads(4)
SOURCE='https://storage.googleapis.com/cvdf-datasets/mnist/'
def read(name,offset):
  raw=subprocess.check_output(['curl','-fsSL','--max-time','20',SOURCE+name])
  return torch.from_numpy(np.frombuffer(gzip.decompress(raw),dtype=np.uint8,offset=offset).copy())
train=read('train-images-idx3-ubyte.gz',16).reshape(-1,784)
test=read('t10k-images-idx3-ubyte.gz',16).reshape(-1,784)
labels=read('t10k-labels-idx1-ubyte.gz',8)
assert len(train)==60000 and len(test)==len(labels)==10000
assert labels.max()==9
train=train[torch.randperm(len(train))[:12000]].float()/255
test=test.float()/255
ae_enc=nn.Sequential(nn.Linear(784,256),nn.ReLU(),nn.Linear(256,32))
ae_dec=nn.Sequential(nn.Linear(32,256),nn.ReLU(),nn.Linear(256,784),nn.Sigmoid())
vae_enc=nn.Sequential(nn.Linear(784,256),nn.ReLU())
mu=nn.Linear(256,64); logvar=nn.Linear(256,64)
vae_dec=nn.Sequential(nn.Linear(64,256),nn.ReLU(),nn.Linear(256,784),nn.Sigmoid())
class Adam:
  def __init__(self,pars):
    self.pars=pars
    self.ms=[torch.zeros_like(p) for p in pars]
    self.vs=[torch.zeros_like(p) for p in pars]
    self.t=0
  def zero_grad(self):
    for p in self.pars:p.grad=None
  @torch.no_grad()
  def step(self):
    self.t+=1
    for p,m,v in zip(self.pars,self.ms,self.vs):
      g=p.grad
      m.mul_(.9).add_(g,alpha=.1);v.mul_(.999).addcmul_(g,g,value=.001)
      p.addcdiv_(m/(1-.9**self.t),(v/(1-.999**self.t)).sqrt().add_(1e-8),value=-.001)
ao=Adam([*ae_enc.parameters(),*ae_dec.parameters()])
vo=Adam([*vae_enc.parameters(),*mu.parameters(),*logvar.parameters(),*vae_dec.parameters()])
losses=[]
for epoch in range(3):
  am=[];vm=[]
  for ix in torch.randperm(len(train)).split(128):
    x=train[ix]
    ao.zero_grad()
    a=F.mse_loss(ae_dec(ae_enc(x)),x)
    a.backward();ao.step()
    vo.zero_grad();h=vae_enc(x);m=mu(h); l=logvar(h)
    z=m+torch.randn_like(m)*torch.exp(l/2)
    v=(F.binary_cross_entropy(vae_dec(z),x,reduction='sum')+.5*(m.square()+l.exp()-l-1).sum())/len(x)
    v.backward();vo.step()
    am.append((a.item(),len(x)));vm.append((v.item(),len(x)))
  losses.append([sum(k*n for k,n in q)/len(train) for q in (am,vm)])
assert np.isfinite(losses).all()
def emit(image,name):
  f=io.BytesIO();image.save(f,format='PNG');outputs[name]=base64.b64encode(f.getvalue()).decode()
outputs={}
with torch.no_grad():
  ids=[int((labels==digit).nonzero()[0]) for digit in (2,7)]
  x=test[ids];ends=ae_enc(x)
  a=torch.linspace(0,1,9)[:,None]
  imgs=ae_dec((1-a)*ends[0]+a*ends[1]).reshape(-1,28,28)
  canvas=Image.new('RGB',(716,125),'#f4f6fb'); draw=ImageDraw.Draw(canvas)
  draw.text((10,7),'MNIST autoencoder: held-out latent interpolation',fill='#142236',font=ImageFont.load_default(size=17))
  for i,im in enumerate(torch.cat([x[:1].reshape(1,28,28),imgs,x[1:].reshape(1,28,28)])):
    thumb=Image.fromarray((im.clamp(0,1).numpy()*255).astype(np.uint8)).resize((56,56),Image.Resampling.NEAREST)
    canvas.paste(thumb,(10+i*64,36))
    name='Input 2' if i==0 else ('Input 7' if i==10 else f'{(i-1)/8:.2f}')
    draw.text((13+i*64,98),name,fill='#142236')
  emit(canvas,'mnist-ae-held-out-interpolation')
  indices=torch.arange(2000)
  z=mu(vae_enc(test[indices]));centered=z-z.mean(0)
  _,_,vh=torch.linalg.svd(centered,full_matrices=False)
  xy=centered@vh[:2].T
  assert torch.isfinite(xy).all()
  lo=xy.amin(0); hi=xy.amax(0); coords=((xy-lo)/(hi-lo)).numpy()
  canvas=Image.new('RGB',(640,420),'#f4f6fb'); draw=ImageDraw.Draw(canvas)
  draw.text((14,9),'MNIST VAE: held-out latent means projected by PCA',fill='#142236',font=ImageFont.load_default(size=17))
  draw.rectangle((50,45,530,350),outline='#a0afc3')
  colors=['#0369A1','#C2410C','#15803D','#A21CAF','#7C3AED','#A16207','#DB2777','#0F766E','#374151','#B91C1C']
  for (x,y),d in zip(coords,labels[indices]):
    x=55+x*470; y=345-y*295
    draw.ellipse((x-2,y-2,x+2,y+2),fill=colors[int(d)])
  for d,col in enumerate(colors):
    draw.ellipse((553,53+d*25,563,63+d*25),fill=col);draw.text((575,52+d*25),str(d),fill='#142236')
  draw.text((18,44),'PC 2',fill='#142236');draw.text((273,369),'PC 1',fill='#142236')
  emit(canvas,'mnist-vae-held-out-latents')
print(json.dumps({'losses':losses,'images':outputs}))
