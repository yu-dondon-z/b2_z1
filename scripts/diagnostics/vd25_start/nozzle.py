"""Compare the two fixture positions with matched mass, motion plan and controller.

The close camera is added to the *replay only*. It is not an input camera.
The same physical edge formula is cross-checked against the rendered poses.
"""
import sys, os, shutil, subprocess
from contextlib import ExitStack
from pathlib import Path
import cv2
import numpy as np
import mujoco as mj
from PIL import Image, ImageDraw

from cinema import (Clip,MEDIA,W,H,FPS,BG,SKY,TEAL,YELLOW,MUTED,WHITE,CARD,EDGE,RED,
                    field_view,TRIALS,film,read,save,digest,txt,rect,line,progress,header,movie)


def close(clip,idx):
    q=clip.q[clip.first+idx]
    d=clip.data
    d.qpos[:]=q
    m=clip.model
    m.vis.global_.fovy=24.
    m.light_dir[0]=[.13,.25,-.959]
    m.light_pos[0]=[q[0]-1.62,q[1]-1.,4.]
    mj.mj_forward(m,d)
    pivot=d.site("tool_tcp").xpos
    tube=m.geom("link06_collision_0")
    axis=d.geom_xmat[tube.id,8]
    low=1000.*(d.geom_xpos[tube.id,2]-tube.size[1]*abs(axis)-tube.size[0]*np.sqrt(max(0.,1.-axis*axis)))
    assert abs(low-clip.gap[clip.first+idx])<.01,(idx,low,clip.gap[clip.first+idx])
    cam=clip.camera
    cam.lookat[:]=[pivot[0],pivot[1],.112]
    cam.distance=.79
    cam.elevation=-7.
    cam.azimuth=82.
    clip.renderer.update_scene(d,camera=cam,scene_option=clip.option)
    return Image.fromarray(clip.renderer.render())


def graph(d,x,z,idx,color,clock):
    y=602
    w=677
    lo=572
    base=736
    def h(v):
        return min(base,base-round((base-lo)*float(v)/250.))
    def p(t):
        return x+round(w*t/(18*FPS))
    d.rectangle([x,h(55),x+w,h(35)],fill="#225348")
    for this in (0,45,100,200):
        if this!=45:
            line(d,[(x,h(this)),(x+w,h(this))],EDGE,1)
        txt(d,x-8,h(this),str(this),14,TEAL if this==45 else MUTED,False,"rm")
    line(d,[(p(60),lo+19),(p(60),base)],"#698299",1)
    txt(d,p(60),lo+5,"2.4 s 起计分",14,MUTED,False,"mm")
    txt(d,x+w,lo+6,"净空 / mm",15,MUTED,False,"rm")
    if idx>0:
        line(d,[(p(j),h(v)) for j,v in enumerate(z[:idx+1])],color,3)
    u=p(idx)
    v=h(z[idx])
    d.ellipse((u-5,v-5,u+5,v+5),fill=WHITE)
    for sec in (0,3,6,9,12,15,18):
        txt(d,p(sec*FPS),756,f"{sec} s",14,MUTED,False,"mm")


def shot(a,b,idx):
    pic=Image.new("RGB",(W,H),BG)
    d=ImageDraw.Draw(pic)
    t=idx/FPS
    header(d,"同一路线  /  枪口高度对照",f"左弯 2568    /    1 kg    /    {a.tag}    /    原速")
    txt(d,1574,43,f"接管后   {t:05.2f} s",24,WHITE,True,"rm")
    for col,c in enumerate((a,b)):
        x=26+784*col
        color=TEAL if not col else YELLOW
        rect(d,x,82,764,696)
        txt(d,x+18,117,("常规安装" if not col else "高位安装"),23,color,True)
        z=c.gap[c.first:]
        txt(d,x+742,117,f"最低净空   {z[idx]:.1f} mm",26,TEAL if 35<=z[idx]<=55 else YELLOW,True,"rm")
        pic.paste(close(c,idx),(x+10,149))
        # Top 190 rows of the original 640x480 camera, exactly the auxiliary branch crop.
        k=c.index(c.start+t)
        assert k>=0
        rgb=c.cameras["rear"][k,:190,120:520,::-1]
        small=Image.fromarray(cv2.resize(rgb,(300,143),interpolation=cv2.INTER_AREA))
        pic.paste(small,(x+22,410))
        txt(d,x+348,433,"后摄局部    /    采集帧 %02d"%c.obs[k]["seq"],17,MUTED)
        r=c.data_rim[c.obs[k]["seq"]]
        ok=not r["reject"]
        txt(d,x+348,473,"本帧通过轮廓和深度检查" if ok else "本帧不能测量管口高度",21,TEAL if ok else YELLOW,True)
        q=np.searchsorted(c.used_times,c.start+t+1.e-7,side="right")-1
        gain=c.gates[max(0,q)]["gain"]
        txt(d,x+348,515,f"已应用高度辅助权重   {gain:.2f}",19,WHITE)
        graph(d,x+56,z,idx,color,t)
    if t<2.4:
        text="两侧负载、夹持点到喷嘴的距离和策略相同，只改变了工具安装角度和位置。"
    elif t<5.:
        text="左侧后摄顶部开始看到白色管口。需要多帧相互印证，高度辅助才会生效。"
    elif t<12.:
        text="绿色带为 35–55 mm 目标区间。右侧缺少可靠测量，保持原来的动作，不主动向下补偿。"
    else:
        text=f"两侧都按时停下。按 100 Hz 计分，常规安装的高度达标帧占 {a.hit:.1f}%，高位安装为 {b.hit:.1f}%。"
    txt(d,27,810,text,23,WHITE,True)
    txt(d,27,849,"侧面为仿真近景回放，曲线显示仿真管口下缘净空。后摄局部按采集时刻显示，控制另有 350 ms 延迟。",17,MUTED)
    progress(d,idx,18*FPS)
    return pic


def run(preview=False):
    field_view.FFMPEG=Path(os.getenv("R5S_FFMPEG") or shutil.which("ffmpeg") or str(field_view.FFMPEG))
    dest=MEDIA/"vd25_nozzle.mp4"
    with ExitStack() as stack:
        a,b=(Clip(stack,name,"bend4",744,248) for name in ("left","high"))
        np.testing.assert_array_equal(a.road,b.road)
        assert a.s["case"]==b.s["case"] and a.s["stop_reason"]==b.s["stop_reason"]=="X"
        for c in (a,b):
            c.data_rim={r["seq"]:r for r in read(c.root/"rim.json")["records"]}
            assert len(c.data_rim)==len(c.obs)
            assert read(c.root/"scene.json")["mass"]==1.0
        assert b.hit==0. and all(not r["gain"] and not r["trim"] for r in b.gates)
        n=18*FPS
        still=round(9.4*FPS)
        if preview:
            for idx in (18,still,n-10):
                shot(a,b,idx).resize((1000,562)).save(TRIALS/(f"nozzle{idx}.jpg"),quality=94)
            return
        def frames():
            for i in range(n):
                pic=shot(a,b,i)
                if i==still:pic.save(dest.with_suffix(".jpg"),quality=94)
                if i%100==0:print(i,flush=True)
                yield pic
        tmp=dest.with_suffix(".working.mp4")
        assert movie(tmp,frames(),W,H,FPS)==n
        subprocess.run([str(field_view.FFMPEG),"-v","error","-xerror","-i",str(tmp),"-f","null","-"],check=True)
        cap=cv2.VideoCapture(str(tmp))
        assert cap.get(cv2.CAP_PROP_FPS)==FPS and cap.get(cv2.CAP_PROP_FRAME_COUNT)==n
        cap.release()
        tmp.replace(dest)
        save(dest.with_suffix(".json"),dict(file=dest.name,width=W,height=H,frames=n,fps=FPS,seconds=n/FPS,
            bytes=dest.stat().st_size,sha256=digest(dest),trials=[a.report(),b.report()]))
        print(dest.name,n,digest(dest),flush=True)


if __name__=="__main__":
    run("--preview" in sys.argv)
