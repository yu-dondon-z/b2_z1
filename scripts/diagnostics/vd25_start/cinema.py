"""Draw MuJoCo poses at their logged times. Sensor panels use capture time, not inference time."""
import os
import argparse
import shutil
from contextlib import ExitStack
from tempfile import TemporaryDirectory
from unittest.mock import patch
from pathlib import Path
import cv2
import numpy as np
from PIL import Image, ImageDraw
import mujoco as mj

from study import OUT, TRIALS, digest, read, save
from record import recorded
from field_view import label, colour, movie
from cycle import LABELS
from quality import trajectory
import film
import field_view

W,H,FPS = 1600,900,25
BG = "#091321"
CARD = "#102136"
EDGE = "#294257"
WHITE = "#f2f7ff"
MUTED = "#a5bad0"
TEAL = "#51e2c2"
YELLOW = "#ffca73"
SKY = "#7cbcff"
RED = "#ff997e"
MEDIA = OUT/"media"


def txt(d,x,y,s,size=20,c=WHITE,b=False,anchor="lm"):
    label(d,(x,y),s,size,c,b,anchor)


def rect(d,x,y,w,h,fill=CARD):
    d.rounded_rectangle((x,y,x+w-1,y+h-1),12,fill=fill)


def line(d,xy,c=EDGE,w=2):
    d.line(xy,fill=c,width=w)


class Clip:
    def __init__(self,stack,name,tag,w,h,angle=71):
        self.name=name
        self.tag=tag
        self.root=p=recorded(name,tag)
        self.match=read(p/"match.json")
        assert self.match["identical"] and self.match["tag"]==tag
        self.s=s=read(p/"summary.json")
        self.start = s["ready_at"]
        self.brake = s["events"]["braking"]
        self.phases=sorted((v,k) for k,v in s["events"].items())
        self.obs=read(p/"traces.json")
        self.capture=np.array([r["t"] for r in self.obs])
        self.cameras=dict(np.load(p/"cameras.npz"))
        self.gates=read(p/"rim.json")["used"]
        self.used_times=np.array([r["t"] for r in self.gates])
        pre=dict(np.load(p/"preparation.npz"))
        poses = dict(np.load(p/"qpos.npz"))
        assert int(poses["fps"])==FPS and abs(len(pre["qpos"])*.002-self.start)<1.e-6
        assert np.max(abs(pre["qpos"][-1]-poses["qpos"][0]))<1.e-4
        self.q=np.vstack([pre["qpos"][::20],poses["qpos"]])
        t,speed,_,c = trajectory(p)
        self.velocity=speed[::4]
        self.gap=np.r_[pre["gap_mm"][::20],1000.*c["gap"][::4]]
        assert len(self.gap)==len(self.q)
        self.length=len(self.q)/FPS
        self.frames=len(self.q)
        self.first=len(pre["gap_mm"][::20])
        ground=p/"ground.npy"
        if not ground.exists():
            ground=film.OUT/"arm_observation/closed/plus"/p.name/"ground.npy"
        self.road=np.load(ground)
        self.err=1000.*(c["tip"][:,1]-np.interp(c["tip"][:,0],*self.road.T))[::4]
        self.use=(t>=2.4)&(t<min(s["case"]["stop_s"],s["stop_s"])-.01)
        self.hit=100.*np.mean(abs(1000*c["gap"][self.use]-45.)<=10.)
        self.min_gap=s["all_minimum_gap_mm"]
        self.angle=angle
        tmp=Path(stack.enter_context(TemporaryDirectory()))
        actual=read(p/"scene.json")
        if actual["name"]=="mid_up":
            import physical
            scene=physical.Scene(actual["name"],actual["down"],actual["side"],
                                 shift=tuple(actual["shift"]),camera=actual["camera"],
                                 camera_shift=actual["camera_shift"],mass=actual["mass"])
        else:
            scene=film.scene(actual["name"])
        for attr in ("side","down","mass","camera_shift","lever"):
            assert abs(getattr(scene,attr)-actual[attr])<1.e-8
        np.testing.assert_allclose(scene.shift,actual["shift"],atol=1e-8)
        with patch.object(film,"scene",lambda _:scene):
            self.model=m=film.model(tmp,self.road)
        m.vis.global_.offwidth=w
        m.vis.global_.offheight=h
        # Re-light only the external replay. The actual control RGB-D
        # frames above are immutable and were rendered in the simulation.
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
        self.renderer=stack.enter_context(mj.Renderer(m,height=h,width=w))
        self.cache={}

    def phase(self,t):
        return max((t0,k) for t0,k in self.phases if t0<=t+1e-7)[1]

    def shot(self,i):
        q=self.q[i]
        self.data.qpos[:]=q
        self.model.light_pos[0]=[q[0]-1.12,q[1]-1.24,4.]
        mj.mj_forward(self.model,self.data)
        cam=self.camera
        # Follow the base, looking across the arm with a fixed camera angle.
        cam.lookat[:]=q[:3]+[-.315,.0,.04]
        cam.lookat[2]=.385
        cam.distance=2.40
        cam.elevation=-13.
        cam.azimuth=self.angle
        self.renderer.update_scene(self.data,camera=cam,scene_option=self.option)
        return Image.fromarray(self.renderer.render())

    def index(self,t):
        k=int(np.searchsorted(self.capture,t+1e-7,side="right")-1)
        if k<0 or t>self.capture[-1]+.30:
            return -1
        return k

    def sensor(self,k,view,w,h):
        key=(k,view,w,h)
        if key in self.cache:
            return self.cache[key]
        bgr=self.cameras[view][k]
        if view=="depth":
            bgr=colour(bgr)
        else:
            obs=self.obs[k][view]
            bgr=bgr.copy()
            pts=np.rint(obs["uv"]).astype(np.int32)
            if obs["valid"] and len(pts)>=2:
                cv2.polylines(bgr,[pts],False,(26,48,19),8,cv2.LINE_AA)
                cv2.polylines(bgr,[pts],False,(76,255,122),4,cv2.LINE_AA)
                for pt in pts[::max(1,len(pts)//5)]:
                    cv2.circle(bgr,tuple(pt),4,(245,255,180),-1,cv2.LINE_AA)
        rgb = cv2.resize(bgr[:,:,::-1],(w,h),interpolation=cv2.INTER_AREA)
        self.cache[key]=Image.fromarray(rgb)
        return self.cache[key]

    def report(self):
        return dict(self.match,start_s=self.start,stop_s=self.s["stop_s"],stop_reason=self.s["stop_reason"],
                    events=self.s["events"],min_mm=self.min_gap,hit=self.hit,length_s=self.length)


def header(d,main,sub):
    txt(d,26,43,"VD25",33,TEAL,True)
    line(d,[(145,26),(145,60)])
    txt(d,169,43,main,27,WHITE,True)
    txt(d,610,44,sub,19,MUTED)


def progress(d,i,n,x=26,y=879,w=1548):
    rect(d,x,y,w,6,EDGE)
    rect(d,x,y,max(6,int(w*(i+1)/n)),6,TEAL)


def indicator(d,x,y,heading,v,suffix="",color=WHITE):
    txt(d,x,y,heading,17,MUTED)
    txt(d,x,y+35,v+suffix,26,color,True)


def guide(pic,d,clip,i):
    t=i/FPS
    e=clip.s["events"]
    steps=[("趴姿",0.),("起立",e["standing_up"]),("展臂",e["arm_prepare_vd22"]),
           ("视觉检查", e["hover"]),("行走",clip.start),("停车",clip.brake),
           ("收臂",e["arm_return_vd22"]),("趴下",e["lowering"])]
    active=max(j for j,(_,tm) in enumerate(steps) if tm<=t+1e-7)
    for j,(text,tm) in enumerate(steps):
        x=26+143*j
        rect(d,x,752,133,51,TEAL if j==active else CARD)
        txt(d,x+66,777,text,20,BG if j==active else WHITE if j<active else MUTED,j==active,"mm")
    txt(d,26,840,"目标高度    35–55 mm",20,WHITE,True)
    txt(d,294,840,"净空、横偏和切速取自仿真，供回看评分。摄像头按拍摄时刻显示，控制另有 350 ms 延迟。",17,MUTED)


def sensors(pic,d,c,i):
    t=i/FPS
    k=c.index(t)
    x=1184
    rect(d,x,87,390,772)
    if k<0:
        early=t<c.capture[0]
        txt(d,x+22,121,"前后相机",24,WHITE,True)
        txt(d,x+22,176,"展臂后开始采集" if early else "视觉采集结束",24,TEAL,True)
        txt(d,x+22,214,"采集频率约 3.3 帧 / 秒" if early else "最后一帧已隐藏",18,MUTED)
        line(d,[(x+22,261),(x+366,261)])
        if early:
            pairs=[("仿真场景","B2  +  Z1"),("工具载荷",f'{c.s["case"]["mass"]:.1f} kg'),("目标速度","0.20 m/s"),("计划行走",f'{c.s["case"]["stop_s"]:.0f} s')]
        else:
            pairs=[("行走时间",f'{c.s["stop_s"]:.2f} s'),
                   ("停车原因","模拟按下 X" if c.s["stop_reason"]=="X" else "视觉保护"),
                   ("走到停车前的高度达标帧",f"{c.hit:.1f}%"),
                   ("本次流程最低净空",f"{c.min_gap:.1f} mm")]
        for j,(a,b) in enumerate(pairs):
            indicator(d,x+22,305+j*108,a,b)
        line(d,[(x+22,724),(x+366,724)])
        txt(d,x+22,761,"流程测试  /  无出料",19,SKY,True)
        txt(d,x+22,803,"使用定时停车，未检验自动找终点",17,MUTED)
        return
    r=c.obs[k]
    for j,(view,title,y) in enumerate((("front","前摄",115),("rear","后摄",362))):
        txt(d,x+19,y,title,20,WHITE,True)
        txt(d,x+370,y,("绿线为检出路径" if r[view]["valid"] else "当前帧未通过"),
            16,TEAL if r[view]["valid"] else YELLOW,False,"rm")
        if j==0:
            pic.paste(c.sensor(k,view,352,198),(x+19,y+22))
        else:
            pic.paste(c.sensor(k,view,288,216),(x+51,y+22))
    txt(d,x+19,626,"后摄深度",19,WHITE,True)
    txt(d,x+370,626,"近 0.38 m  /  远 0.86 m",16,MUTED,False,"rm")
    pic.paste(c.sensor(k,"depth",224,168),(x+19,650))
    txt(d,x+265,687,"采集帧",17,MUTED)
    txt(d,x+265,721,f'{r["seq"]:02d}',26,WHITE,True)
    ramp=np.linspace(.38,.86,104).reshape(1,-1).repeat(10,axis=0)
    pic.paste(Image.fromarray(colour(ramp)[:,:,::-1]),(x+265,783))
    txt(d,x+265,762,"近             远",15,MUTED)
    txt(d,x+19,840,"深度为相机光轴距离，黑色表示无数据",16,MUTED)


def frame(c,i):
    pic=Image.new("RGB",(W,H),BG)
    d=ImageDraw.Draw(pic)
    t=i/FPS
    side={"straight":"直线","left":"左弯","right":"右弯"}[c.s["case"]["road"]]
    header(d,"B2 + Z1  全流程仿真",f'MuJoCo   /   {side}   /   种子 {c.match["seed"]}   /   {c.tag}   /   原速')
    txt(d,1574,43,f"{t:05.2f}   /   {c.length:.2f} s",24,WHITE,True,"rm")
    pic.paste(c.shot(i),(26,87))
    phase=c.phase(t)
    rect(d,26,637,1138,94)
    indicator(d,45,664,"当前动作",LABELS[phase],"",TEAL)
    gap=c.gap[i]
    active=(phase=="tracking")
    color=TEAL if active and 35<=gap<=55 else YELLOW if active else WHITE
    indicator(d,284,664,"管体最低净空",f"{gap:.1f}"," mm",color)
    j=i-c.first
    indicator(d,521,664,"喷口绝对横偏",f"{abs(c.err[j]):.1f} mm" if active else "—")
    indicator(d,735,664,"喷口切速",f"{c.velocity[j]:.3f} m/s" if active else "—")
    k=np.searchsorted(c.used_times,t+1.e-8,side="right")-1
    indicator(d,960,664,"高度辅助权重",f'{c.gates[k]["gain"]:.2f}' if active and k>=0 else "—")
    guide(pic,d,c,i)
    sensors(pic,d,c,i)
    progress(d,i,c.frames)
    return pic


def compare(left,right,i,n):
    pic=Image.new("RGB",(W,H),BG)
    d=ImageDraw.Draw(pic)
    header(d,"同一急弯  /  两次闭环对照",f'种子 {left.match["seed"]}   /   目标 0.20 m/s   /   原速')
    t=i/FPS
    txt(d,1574,43,f"接管后   {t:05.2f} s",24,WHITE,True,"rm")
    for col,c in enumerate((left,right)):
        x=26+784*col
        color=SKY if col==0 else TEAL
        rect(d,x,84,764,666)
        txt(d,x+20,116,"原版   trim2" if not col else "新版   "+c.tag,23,color,True)
        stamp=c.start+t
        phase=c.phase(stamp)
        active=phase=="tracking"
        status=LABELS[phase] if active else ("提前停车" if c.s["stop_reason"]!="X" else "定时停车")
        txt(d,x+741,116,status,22,WHITE if active else RED if not col else TEAL,True,"rm")
        pic.paste(c.shot(c.first+i),(x+10,148))
        k=c.index(stamp)
        sx=x+25
        if k<0:
            txt(d,sx+165,632,"相机采集已结束",19,MUTED,False,"mm")
        else:
            r=c.obs[k]
            pic.paste(c.sensor(k,"front",352,198),(sx,534))
            if not r["front"]["valid"]:
                d.rectangle((sx,534,sx+351,731),outline=RED,width=3)
            text="前摄   /   第 %d 帧"%r["seq"]
            txt(d,x+402,562,text,19,MUTED)
            title=("沿黑线向远处延伸" if r["front"]["extension"] else "检出路径") if r["front"]["valid"] else "未通过路径检查"
            txt(d,x+402,601,title,25,color if r["front"]["valid"] else RED,True)
        if k<0:
            txt(d,x+402,562,"已执行保护停车" if not col else "已执行定时停车",19,MUTED)
            txt(d,x+402,603,LABELS[phase],24,WHITE,True)
        gap=c.gap[c.first+i]
        txt(d,x+402,659,f"最低净空    {gap:.1f} mm",20,WHITE)
        txt(d,x+402,699,(f"绝对横偏    {abs(c.err[i]):.1f} mm" if active else f'行走时长    {c.s["stop_s"]:.2f} s'),20,WHITE)
    if t<9.6:
        note="同一起点、同一模型权重。两边分别闭环运行，按接管后的时间对齐。"
    elif t<12.08:
        note="弯道远处的黑线超出了原先的搜索范围。新版只在当帧有连续黑线时，才向远处延伸。"
    elif t<18.02:
        note=f'左侧在 {left.s["stop_s"]:.2f} 秒触发视觉保护。右侧仍能检出近处和远处相连的路径。'
    else:
        note=f'右侧在 {right.s["stop_s"]:.2f} 秒按计划触发模拟按键 X。此处未测试自动寻找终点。'
    txt(d,28,789,note,24,WHITE,True)
    txt(d,28,836,"绿色为前摄当帧检出路径。两侧摄像头显示拍摄时刻，控制另有 350 ms 延迟。外部视角和净空数据仅供回看。",18,MUTED)
    progress(d,i,n)
    return pic


def encode(kind,tag,preview=False,name="left"):
    MEDIA.mkdir(parents=True,exist_ok=True)
    field_view.FFMPEG=Path(os.getenv("R5S_FFMPEG") or shutil.which("ffmpeg") or str(field_view.FFMPEG))
    with ExitStack() as stack:
        if kind in ("full","long"):
            c=Clip(stack,"long" if kind=="long" else name,tag,1138,534)
            n=c.frames
            shot=lambda i: frame(c,i)
            still=int((c.start+(27.5 if kind=="long" else 10.5))*FPS)
            details=[c.report()]
        elif kind=="comparison":
            a,b=(Clip(stack,"bend",v,744,366,68.) for v in ("trim2",tag))
            assert a.match["seed"]==b.match["seed"]==8210 and abs(a.start-b.start)<1.e-6
            assert a.s["stop_reason"]!="X" and b.s["stop_reason"]=="X"
            np.testing.assert_array_equal(a.road,b.road)
            np.testing.assert_array_equal(a.q[:a.first],b.q[:b.first])
            n=22*FPS
            shot=lambda i: compare(a,b,i,n)
            still=round(11.84*FPS)
            details=[a.report(),b.report()]
        elif kind=="rear":
            from rear_movie import compare_rear,check_rear
            a,b=(Clip(stack,"rear",v,744,286,68.) for v in ("bend3",tag))
            check_rear(a,b)
            n=20*FPS
            shot=lambda i: compare_rear(a,b,i,n)
            still=round(10.32*FPS)
            details=[a.report(),b.report()]
        else:
            raise ValueError(kind)
        dest=MEDIA/("vd25_"+kind+".mp4")
        if preview:
            for x in (5*FPS,still,n-16):
                shot(x).resize((1040,585),Image.Resampling.LANCZOS).save(TRIALS/(kind+str(x)+".jpg"),quality=93)
            return
        def images():
            for i in range(n):
                v=shot(i)
                if i==still:
                    v.save(dest.with_suffix(".jpg"),quality=94)
                if i%200==0:
                    print(kind,i,"/",n,flush=True)
                yield v
        tmp=dest.with_suffix(".working.mp4")
        count=movie(tmp,images(),W,H,FPS)
        assert count==n
        import subprocess
        subprocess.run([str(field_view.FFMPEG),"-v","error","-xerror","-i",str(tmp),"-f","null","-"],check=True)
        cap=cv2.VideoCapture(str(tmp))
        try:
            assert (int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))==(W,H)
            assert cap.get(cv2.CAP_PROP_FPS)==FPS and int(cap.get(cv2.CAP_PROP_FRAME_COUNT))==n
            for k in (0,still,n-1):
                cap.set(cv2.CAP_PROP_POS_FRAMES,k)
                ok,bgr=cap.read()
                assert ok and bgr.std()>19.
        finally:
            cap.release()
        tmp.replace(dest)
        save(dest.with_suffix(".json"),dict(file=dest.name,width=W,height=H,frames=n,fps=FPS,
             seconds=n/FPS,bytes=dest.stat().st_size,sha256=digest(dest),trials=details))
        print(dest.name,n,digest(dest),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("kind",choices=("full","comparison","long","rear"))
    parser.add_argument("--tag",default="bend4")
    parser.add_argument("--profile",default="left",choices=("left","offset"))
    parser.add_argument("--preview",action="store_true")
    args=parser.parse_args()
    encode(args.kind,args.tag,args.preview,args.profile)
