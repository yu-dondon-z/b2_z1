"""Replay an R5R and a VD25 rollout initialized on exactly the same synthetic road."""
from contextlib import ExitStack
from tempfile import TemporaryDirectory
import os
from pathlib import Path
import shutil
import subprocess
import sys

import cv2
import numpy as np
import mujoco as mj
from PIL import Image, ImageDraw

from legacy import directory, cases, verify, TARGET, folder
from cinema import (film,read,save,digest,txt,line,rect,progress,field_view,movie,
                    W,H,FPS,BG,TEAL,SKY,RED,YELLOW,MUTED,WHITE,MEDIA,TRIALS,CARD,Clip)
from quality import trajectory

N=23*FPS
KINDS=("vd24_pc4_20261222_r5r","vd24_pc4_20261222_r5s")


class Direct:
    def __init__(self,stack,p,tag):
        self.tag=tag
        self.root=p
        self.s=s=read(p/"summary.json")
        assert s["release"]==KINDS[int(tag==TARGET)]
        assert s["stop_reason"]=="X" and not s["trip"] and s["final_mode"]=="prone_hold"
        with np.load(p/"qpos.npz") as f:
            assert f["fps"]==FPS
            self.q=f["qpos"]
        t,speed,_,c=trajectory(p)
        self.t=t
        self.gap=c["gap"]*1e3
        self.foot=np.maximum(0,c["foot_height"]*1e3)
        self.speed=speed
        self.distance=c["base"][:,0]-c["base"][0,0]
        self.road=np.load(film.OUT/"arm_observation/closed/plus"/p.name/"ground.npy")
        self.lat=1e3*np.abs(c["tip"][:,1]-np.interp(c["tip"][:,0],*self.road.T))
        self.model=m=film.model(Path(stack.enter_context(TemporaryDirectory())),self.road)
        w,h=744,358
        m.vis.global_.offwidth=w
        m.vis.global_.offheight=h
        m.vis.quality.shadowsize=2048
        m.vis.map.shadowclip=1.15
        m.vis.map.zfar=24.
        m.light_dir[0]=np.array([.20,.31,-1.])/np.linalg.norm([.20,.31,-1.])
        m.light_diffuse[:]=.61
        m.vis.headlight.diffuse[:]=[.30,.32,.36]
        m.vis.headlight.ambient[:]=[.20,.23,.26]
        self.data=mj.MjData(m)
        self.camera=mj.MjvCamera()
        self.option=mj.MjvOption()
        self.option.geomgroup[3:]=0
        self.angle=75.
        self.renderer=stack.enter_context(mj.Renderer(m,height=h,width=w))
        # Independently compute physical clearance from the cylinder in
        # every displayed pose before producing any frame.
        tube=m.geom("link06_collision_0")
        z=[]
        for i in range(N):
            self.data.qpos[:]=self.q[i]
            mj.mj_forward(m,self.data)
            axis=self.data.geom_xmat[tube.id,8]
            z.append(1e3*(self.data.geom_xpos[tube.id,2]-tube.size[1]*abs(axis)
                         -tube.size[0]*np.sqrt(max(0.,1-axis*axis))))
        self.fit=float(np.max(abs(z-self.gap[:4*N:4])))
        assert self.fit<.01
        self.shot=lambda i:Clip.shot(self,i)

    def description(self):
        return dict(tag=self.tag,seed=self.s["case"]["seed"],stop_s=self.s["stop_s"],
                    contact=bool(self.s["all_contacts"]),p95_mm=self.s["gt_p95_mm"],
                    min_mm=self.s["all_minimum_gap_mm"],pose_error_mm=self.fit,
                    qpos=digest(self.root/"qpos.npz"),contacts=digest(self.root/"contacts.npz"),
                    distance=self.s["walk_x"],same_initial=True)


def plot(d,a,x,k):
    colors=(SKY,YELLOW,"#c99eff",TEAL)
    txt(d,x+18,598,"足底离地高度  /  最近 3 秒",17,WHITE,True)
    txt(d,x+743,598,"0 至 90 mm",16,MUTED,False,"rm")
    for index,(name,color) in enumerate(zip(("左前","右前","左后","右后"),colors)):
        y=628+index*37
        txt(d,x+17,y+9,name,16,color)
        line(d,[(x+80,y+23),(x+728,y+23)],"#344760",1)
        points=[(x+728-(k-r)*648/300.,y+23-min(90.,float(a.foot[r,index]))*.32)
                for r in range(max(0,k-300),k+1)]
        if len(points)>1:line(d,points,color,2)
        xx,yy=points[-1]
        d.ellipse((xx-3,yy-3,xx+3,yy+3),fill=color)


def frame(items,i):
    pic=Image.new("RGB",(W,H),BG)
    d=ImageDraw.Draw(pic)
    txt(d,26,42,"VD24 和 VD25  /  同一左弯",29,WHITE,True)
    txt(d,549,42,"MuJoCo   /   1 kg   /   种子 2568   /   同一安装与延迟",20,MUTED)
    t=i/FPS
    txt(d,1574,42,f"接管后  {t:05.2f} s",23,WHITE,True,"rm")
    for l,a in enumerate(items):
        color=TEAL if l else SKY
        k=4*i
        x=26+784*l
        active=t<a.s["stop_s"]
        rect(d,x,80,764,693)
        txt(d,x+19,114,"VD24   /   R5R" if not l else "VD25   /   "+a.tag,24,color,True)
        text="视觉行走" if active else "停车"
        txt(d,x+741,114,text,20,WHITE,True,"rm")
        pic.paste(a.shot(i),(x+10,142))
        g=a.gap[k]
        cols=[("最低净空",f"{g:.1f} mm",RED if g<=0 else TEAL if 35<=g<=55 else YELLOW),
              ("枪口横偏",f"{a.lat[k]:.1f} mm" if active else "—",WHITE),
              ("底盘前进",f"{a.distance[k]:.2f} m",WHITE),
              ("曾出现触地" if (a.gap[:k+1]<=0).any() else "未检出触地",
               "贴地" if g<=0 else "离地",RED if g<=0 else color)]
        for j,(key,s,c) in enumerate(cols):
            txt(d,x+18+184*j,521,key,17,MUTED)
            txt(d,x+18+184*j,553,s,23,c,True)
        plot(d,a,x,k)
    if t<2.4:
        note="两台机器人从相同的展臂姿态开始。左右均独立渲染前后摄并闭环行走。"
    elif t<12.:
        note="净空取管体最低点的离地距离。红色表示仿真管体触及地面，负数表示接触模型发生少量穿入。"
    elif t<18.:
        note="两个镜头分别跟随底盘，请用下方的前进距离比较进度。足底接触时曲线按零高度显示。"
    else:
        note="两边都在 18 秒按计划停车。整局最低净空分别为 −1.5 和 33.1 mm，只有右侧未触地。"
    txt(d,28,808,note,21,WHITE,True)
    txt(d,28,845,"仿真采用相同的刚性工具假设，无法由此判断现场是否发生碰地。两版的网络、配准与接管方式均有差别。",17,MUTED)
    progress(d,i,N)
    return pic


def encode(preview=False):
    MEDIA.mkdir(parents=True,exist_ok=True)
    field_view.FFMPEG=Path(os.getenv("R5S_FFMPEG") or shutil.which("ffmpeg") or str(field_view.FFMPEG))
    j=next(j for j in cases() if j[3]==0 and j[2]==4)
    old=directory(j)
    new=folder(j)
    verify(old)
    with ExitStack() as stack:
        a=Direct(stack,old,"R5R")
        b=Direct(stack,new,TARGET)
        np.testing.assert_array_equal(a.road,b.road)
        np.testing.assert_allclose(a.q[0],b.q[0],atol=1.e-10,rtol=0.)
        assert digest(old/"scene.json")==digest(new/"scene.json")
        for k in ("case","offset","yaw","lag_s","period_s","ready_at","events"):
            assert a.s[k]==b.s[k]
        assert a.s["all_contacts"]>0 and b.s["all_contacts"]==0
        assert round(a.s["all_minimum_gap_mm"],1)==-1.5 and round(b.s["all_minimum_gap_mm"],1)==33.1
        still=next(i for i in range(170,380) if a.gap[4*i]<-.2 and 35<=b.gap[4*i]<=55)
        if preview:
            for k in (still,490):
                frame((a,b),k).resize((1040,585),Image.Resampling.LANCZOS).save(TRIALS/f"legacy{k}.jpg",quality=94)
            return
        dest=MEDIA/"vd25_legacy.mp4"
        tmp=dest.with_suffix(".working.mp4")
        def images():
            for i in range(N):
                pic=frame((a,b),i)
                if i==still:pic.save(dest.with_suffix(".jpg"),quality=94)
                if i%150==0:print(i,flush=True)
                yield pic
        assert movie(tmp,images(),W,H,FPS)==N
        subprocess.run([str(field_view.FFMPEG),"-v","error","-xerror","-i",str(tmp),"-f","null","-"],check=True)
        tmp.replace(dest)
        save(dest.with_suffix(".json"),dict(file=dest.name,width=W,height=H,fps=FPS,seconds=N/FPS,
            frames=N,bytes=dest.stat().st_size,sha256=digest(dest),trials=[a.description(),b.description()]))
        print(dest.name,digest(dest))


if __name__=="__main__":
    encode("--preview" in sys.argv)
