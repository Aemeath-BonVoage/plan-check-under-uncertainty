"""第三步的独立复核：按判据的文字另写一遍，只借用随机数，逐墙比较计数。python check_online.py"""
import sys, math, json, ast, csv; sys.path.insert(0,'.')
import numpy as np
from online import ground, run, Online, Fixed
from part8_online import SCENE
par=json.load(open('结果/第三步_参数.json',encoding='utf-8')); p=par['在线校正']['1.0']; mf=par['固定倍数']['1.0']
grid=[0.5*16**(i/44) for i in range(45)]
def mine(walls,mode):
    hist=[]; res=[]
    def m():
        if mode=='f': return mf
        w=[]
        for g in grid:
            l=-((math.log(g)-.35)/.6)**2/2
            for nu,d in hist: v=2*.577**2+g*11.55*d; l+=-math.log(v)/2-nu*nu/v/2
            w.append(l)
        a=max(w); w=[math.exp(x-a) for x in w]; s=sum(w); c=0; pc=pg=None
        for g,x in zip(grid,w):
            c+=x/s
            if c>=p: return g if pc is None else pg+(g-pg)*(p-pc)/(c-pc)
            pc,pg=c,g
    lim=lambda mm,d,u,T: 2*math.sqrt(.577**2+mm*11.55*d+(.6*u)**2)<=T
    for t,k,b,z in walls:
        cnt=[0]*5; pos=dist=0.; e=z[-1,0]*.6
        for i,n in enumerate(t['要求']):
            s=t['槽'][n]['u']; T=t['槽'][n]['T']; tu=sorted(t['标记'].values(),key=lambda a:abs(a-s))[0]; inview=-.38<=s-tu<=.44; mm=m()
            can=lim(mm,dist+abs(s-pos),s,T); after=lim(mm,0 if inview else abs(s-tu),s,T)
            if not can and not after: cnt[2]+=1; continue
            if inview:
                L=abs(s-pos); e+=z[i,0]*math.sqrt(k*14.85*L); new=.6*z[i,1]
                if dist+L>=.05: hist.append((new-e,dist+L))
                e,dist,pos=new,0.,s; cnt[0]+=1
            elif not can:
                L=abs(tu-pos); e+=z[i,0]*math.sqrt(k*14.85*L); new=.6*z[i,1]
                if dist+L>=.05: hist.append((new-e,dist+L))
                dist=abs(s-tu); e=new+z[i,2]*math.sqrt(k*14.85*dist); pos=s; cnt[1]+=1
            else: L=abs(s-pos); e+=z[i,0]*math.sqrt(k*14.85*L); dist+=L; pos=s
            if not lim(m(),dist,s,T): cnt[2]+=1; continue
            cnt[3]+=1; cnt[4]+=abs(b*s+e)>T
        res.append(tuple(cnt))
    return res
bad=0; tot=0
for i in range(400):
    r=np.random.default_rng((9001,0,i)); w=ground(r,SCENE['主要情形'][1](r))
    for mode,g in (('o',Online(p)),('f',Fixed(mf))):
        a,b_=mine(w,mode),[tuple(int(x) for x in y) for y in run(w,g)]; bad+=sum(x!=y for x,y in zip(a,b_)); tot+=6
print(f'另写程序逐墙比较：{tot} 面墙，不一致 {bad}')
