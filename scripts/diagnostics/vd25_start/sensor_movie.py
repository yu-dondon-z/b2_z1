"""Frame-accurate replay of a single simulated rear sensor stream with paired observations."""
from pathlib import Path
import os
import shutil
import sys
import cv2
import numpy as np
from PIL import Image,ImageDraw

from sensor_capture import JOB,LABEL,TRIALS,read,folder,save,digest
from cinema import (W,H,FPS,BG,WHITE,RED,MUTED,SKY,TEAL,YELLOW,txt,rect,header,
                    progress,field_view,colour,movie,MEDIA)

HOLD=3*FPS
N=18*FPS+HOLD


def encode(preview=False):
    base=TRIALS/"sensor_capture"
    p=folder(JOB,TRIALS/LABEL)
    s=read(p/"summary.json")
    assert s["stop_reason"]=="X" and s["case"]["seed"]==96310
    trace=read(base/"trace.json")
    hist=read(p/"sensor.json")["history"]
    rear=read(p/"rear.json")
    data=read(p/"rim.json")
    r=data["records"]
    shots=np.array([q["t"]-s["ready_at"] for q in r])
    anchor=int(np.ceil(FPS*shots[33]))
    assert abs(shots[33]-6.904)<.001 and r[33]["reject"]=="depth holes"
    assert len(trace)==len(hist)==len(shots)==len(rear)==71
    assert hist[33]["removed"]==1288 and hist[33]["candidates"]==2569
    assert rear[33]["valid"] and round(rear[33]["path"]*100,1)==42.8
    with np.load(base/"raw.npz") as files:
        frames={key:files[key] for key in files.files}
    cache={}
    def images(k):
        if k in cache:
            return cache[k]
        raw=frames["unfiltered"][k]
        bgr=frames["input"][k].copy()
        uv=np.rint(trace[k]["uv"]).astype(np.int32)
        assert rear[k]["seq"]==trace[k]["seq"]==r[k]["seq"]==hist[k]["seq"]==k+1
        if len(uv)>1:
            cv2.polylines(bgr,[uv],False,(80,244,114),3,cv2.LINE_AA)
        depth=frames["depth"][k]
        z=colour(depth)
        holes=frames["removed"][k]
        assert int(holes.sum())==hist[k]["removed"] and np.all(depth[holes]==0)
        z[holes]=(0,0,0)
        out=[]
        for a in (raw,bgr,z):
            rgb=Image.fromarray(a[:,:,::-1])
            mini=rgb.resize((480,360),Image.Resampling.LANCZOS)
            # Use the same crop on all three copies, with no interpolation of missing depth.
            crop=rgb.crop((200,0,440,80)).resize((480,160),Image.Resampling.NEAREST)
            out.append((mini,crop))
        cache[k]=out
        return out

    def draw(i):
        pin=anchor<=i<anchor+HOLD
        t=(min(i,anchor) if i<anchor+HOLD else i-HOLD)/FPS
        k=int(np.searchsorted(shots,t+1.e-8,side="right")-1)
        if pin:assert k==33
        assert 0<=k<len(shots) and shots[k]<=t+1.e-6
        pair=hist[k]
        info=rear[k]
        status=r[k].get("reject","")
        pic=Image.new("RGB",(W,H),BG)
        d=ImageDraw.Draw(pic)
        header(d,"寻线和测高分开看","后摄全图干扰   /   同一姿态   /   左弯 96310")
        txt(d,1574,43,f"第 {k+1} 帧   ·   接管后 {shots[k]:.2f} s",23,WHITE,True,"rm")
        tiles=images(k)
        for n,(title,sub,c) in enumerate([
                ("原始后摄画面","同一次采集，仅作对照",SKY),
                ("模糊后送入视觉","绿线是后摄提取到的路径",TEAL),
                ("送入视觉的深度","黑色为空洞，暖色近，冷色远",YELLOW)]):
            x=26+520*n
            rect(d,x,83,508,641)
            txt(d,x+16,115,title,23,c,True)
            txt(d,x+16,150,sub,18,MUTED)
            pic.paste(tiles[n][0],(x+14,175))
            pic.paste(tiles[n][1],(x+14,550))
            d.rectangle((x+164,175,x+343,234),outline=c,width=2)
        path=f'寻线通过   {100*info["path"]:.1f} cm' if info["valid"] else "寻线未通过"
        txt(d,31,769,path,25,TEAL if info["valid"] else RED,True)
        desc={"depth holes":"管口深度空洞","ambiguous or incomplete sleeve":"纸套轮廓不完整"}
        msg="本帧通过测高筛选" if not status else "测高未通过   ·   "+desc.get(status,"缺少可靠观测")
        txt(d,547,769,msg,23,TEAL if not status else YELLOW,True)
        count=pair["candidates"]
        fraction=(f'置空 {pair["removed"]:,} / {count:,} 点　{100*pair["removed"]/count:.1f}%'
                  if count else "本帧未能定位可加空洞的纸套")
        txt(d,1072,769,fraction,22,WHITE,True)
        if pin:
            note="第 34 帧定格 3 秒。黑线的深度仍可用，纸套区域约一半候选点失去深度。"
        else:
            note="下方为上方框内的同一局部。每帧先在后摄整幅彩色图加入模糊，再将该帧与带纸套空洞的深度一起送入识别。"
        txt(d,30,820,note,19,WHITE)
        txt(d,30,852,"画面按采集时间显示，实际控制另有延迟。仿真扰动参考旧实机的光学特征，图中没有实拍内容。",17,MUTED)
        progress(d,i,N)
        return pic

    MEDIA.mkdir(exist_ok=True,parents=True)
    field_view.FFMPEG=Path(os.getenv("R5S_FFMPEG") or shutil.which("ffmpeg") or str(field_view.FFMPEG))
    dest=MEDIA/"vd25_optics.mp4"
    still=draw(anchor)
    still.save(dest.with_suffix(".jpg"),quality=96)
    if preview:return
    tmp=dest.with_suffix(".working.mp4")
    assert movie(tmp,(draw(i) for i in range(N)),W,H,FPS)==N
    tmp.replace(dest)
    save(dest.with_suffix(".json"),dict(file=dest.name,width=W,height=H,fps=FPS,frames=N,seconds=N/FPS,
         sha256=digest(dest),bytes=dest.stat().st_size,trials=[dict(seed=96310,tag="bend4",identical=True,
            contact=digest(p/"contacts.npz"),decisions=digest(p/"rear.json"),sensor=digest(p/"sensor.json"),
            hold_s=HOLD/FPS,seq=34,capture_s=shots[33],mp4_s=anchor/FPS)]))
    print(dest.name,N,digest(dest))


if __name__=="__main__":
    encode("--preview" in sys.argv)
