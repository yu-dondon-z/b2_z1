"""Pair real simulated sensor inputs for the tight left turn, never feeding overlay data to control."""
import os
from pathlib import Path
from unittest.mock import patch
import subprocess
import sys
import cv2
import numpy as np
from PIL import Image,ImageDraw
from study import TRIALS,OUT,read,digest,folder,save
from rear_optics import measure,ALL
from transfer import Transfer
from cinema import txt,rect,SKY,WHITE,MUTED,TEAL,YELLOW,RED,BG
import rollout

MODES=("clean","blur","holes","optics")
JOB=ALL[46]
DEST=TRIALS/"bend_96356"
PUBLIC=OUT/"results/rear"


def capture(mode):
    import vd24_mount
    base=DEST/mode
    ref=folder(JOB,TRIALS if mode=="clean" else TRIALS/("sensor_"+mode))
    p=folder(JOB,base)
    assert read(ref/"summary.json")["case"]["seed"]==96356
    assert not p.exists()
    trace=Transfer(JOB[2])
    original=vd24_mount.HoverCamera.capture
    frames={}
    notes=[]
    def camera(instance,packet_fn,fm,fi,rm,ri,z,sensor,since):
        rgb,depth=measure(ri,z,rm,trace) if mode!="clean" else (ri,z)
        if mode=="holes":rgb=ri
        if mode=="blur":depth=z
        packet,meta=original(instance,packet_fn,fm,fi,rm,rgb,depth,sensor,since)
        seq=int(rm["sequence"])
        if seq in (56,57,58):
            assert seq==fm["sequence"]
            a,b=packet["front"],packet["rear"]
            frames["front"+str(seq)]=fi.copy()
            frames["rear"+str(seq)]=rgb.copy()
            notes.append(dict(seq=seq,front=bool(a["valid"]),rear=bool(b["valid"]),
                front_uv=a.get("waypoints_uv",[]) if a["valid"] else [],
                rear_uv=b.get("waypoints_uv",[]) if b["valid"] else [],
                reason=a.get("reason"),support_m=b.get("path_length_m")))
        return packet,meta
    os.environ["R5S_NEW_ROADS"]=str(JOB[-1])
    with patch.object(rollout,"TRIALS",base),patch.object(vd24_mount.HoverCamera,"capture",camera):
        rollout.one(JOB)
    for f in ("summary.json","scene.json","ground.npy","feet.npz","velocity.npz","contacts.npz",
              "rim.json","rear.json","inputs.json","lower.json"):
        assert digest(p/f)==digest(ref/f),f
    assert len(notes)==3
    save(base/"decision.json",notes)
    np.savez_compressed(base/"pair.npz",**frames)
    print(mode,[r["front"] for r in notes],flush=True)


def overlay(im,uv,valid):
    result=im.copy()
    if valid:
        pts=np.rint(uv).astype(np.int32)
        assert len(pts)>1
        cv2.polylines(result,[pts],False,(25,48,11),6,cv2.LINE_AA)
        cv2.polylines(result,[pts],False,(80,255,118),3,cv2.LINE_AA)
    return Image.fromarray(result[:,:,::-1])


def render():
    pic=Image.new("RGB",(1640,928),BG)
    d=ImageDraw.Draw(pic)
    txt(d,28,40,"VD25    /    同一急左弯，前摄为什么提前停车",31,WHITE,True)
    txt(d,1610,42,"MuJoCo   ·   种子 96356   ·   第 58 帧",22,SKY,True,"rm")
    txt(d,28,90,"四次独立闭环，前摄未加干扰。各局运动不同，观察到的线也会变化。绿色为当帧通过检查的路径。",21,MUTED)
    data=[]
    for i,mode in enumerate(MODES):
        root=DEST/mode
        p=folder(JOB,root)
        s=read(p/"summary.json")
        r=read(root/"decision.json")[-1]
        with np.load(root/"pair.npz") as source:
            a=overlay(source["front58"],r["front_uv"],r["front"])
            b=overlay(source["rear58"],r["rear_uv"],r["rear"])
        x=20+i*402
        rect(d,x,124,394,702)
        tone=TEAL if r["front"] else RED
        txt(d,x+14,159,["正常后摄","仅后摄彩色图模糊","仅纸套深度空洞","后摄模糊与空洞"][i],23,WHITE,True)
        pic.paste(a.resize((368,207),Image.Resampling.LANCZOS),(x+13,193))
        txt(d,x+14,425,"前摄   ·   "+("路径有效" if r["front"] else "近处路径未通过"),19,tone,True)
        pic.paste(b.resize((368,276),Image.Resampling.LANCZOS),(x+13,454))
        assert r["rear"] and r["seq"]==58
        txt(d,x+14,754,f'后摄   ·   路径长 {100*r["support_m"]:.1f} cm',18,TEAL)
        txt(d,x+14,797,("定时停车" if s["stop_reason"]=="X" else "提前保护停车")+f'   {s["stop_s"]:.2f} s',21,tone,True)
        frames=read(root/"decision.json")
        data.append(dict(mode=mode,seed=s["case"]["seed"],stop_s=s["stop_s"],reason=s["stop_reason"],
                         matched=True,decisions=[{k:v for k,v in f.items() if not k.endswith("_uv")} for f in frames],
                         control=digest(p/"velocity.npz"),front=digest(p/"inputs.json")))
    txt(d,28,859,"第三列首次拒绝在第 57 帧，第四列在第 58 帧。上排显示前摄，下排显示后摄。",21,WHITE)
    txt(d,28,898,"四局的后摄都能提取黑线。此图显示触发条件，无法仅据此确定运动差异由哪一个控制环节造成。",18,MUTED)
    PUBLIC.mkdir(parents=True,exist_ok=True)
    pic.save(PUBLIC/"paired_96356.jpg",quality=96)
    save(PUBLIC/"paired_96356.json",data)


if __name__=="__main__":
    if len(sys.argv)==2 and sys.argv[1] in MODES:
        capture(sys.argv[1])
    else:
        for mode in MODES:
            if not (DEST/mode/"pair.npz").exists():
                subprocess.run([sys.executable,"-u",str(Path(__file__).resolve()),mode],check=True)
        render()
