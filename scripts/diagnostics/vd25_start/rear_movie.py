"""Synchronized rear-camera failure and recovery, with full timestamps and matched images."""
import numpy as np
from PIL import Image, ImageDraw

from cinema import (W,H,FPS,BG,WHITE,RED,MUTED,SKY,TEAL,YELLOW,CARD,txt,line,
                    rect,header,progress,read,LABELS)


def check_rear(a,b):
    assert a.match["seed"]==b.match["seed"]==2568 and a.start==b.start
    assert a.s["stop_reason"]=="vision_or_original_stop" and b.s["stop_reason"]=="X"
    assert abs(a.s["stop_s"]-10.28)<.002
    assert np.array_equal(a.road,b.road)
    np.testing.assert_array_equal(a.q[:a.first+257],b.q[:b.first+257])
    for k in ("front","rear","depth"):
        np.testing.assert_array_equal(a.cameras[k][:44],b.cameras[k][:44])
    assert a.obs[43]["seq"]==b.obs[43]["seq"]==44
    assert not a.obs[43]["rear"]["valid"] and b.obs[43]["rear"]["valid"]
    assert a.obs[43]["rear"]["reason"]=="rear path lacks near-body longitudinal evidence"
    assert a.obs[42]["rear"]["valid"] and a.obs[44]["rear"]["valid"]
    detail,=read(b.root/"lower.json")
    assert detail["points"]==64 and detail["step"]==19 and detail["median_width"]==20.
    assert detail["first"]==96 and detail["last"]==471
    q=read(b.root/"rear.json")[43]
    assert q["seq"]==44 and q["valid"] and abs(q["path"]-.378)<.001
    assert len(a.q)>a.first+20*FPS and len(b.q)>b.first+20*FPS


def compare_rear(a,b,i,n):
    pic=Image.new("RGB",(W,H),BG)
    d=ImageDraw.Draw(pic)
    t=i/FPS
    header(d,"后摄第 44 帧  /  两次闭环","同一起点与噪声   /   左弯 2568   /   原速")
    txt(d,1574,43,f"接管后   {t:05.2f} s",24,WHITE,True,"rm")
    for col,c in enumerate((a,b)):
        x=26+784*col
        color=TEAL if col else SKY
        rect(d,x,83,764,671)
        title="bend4   保留下方连续实测段" if col else "bend3   原后摄提取"
        txt(d,x+18,116,title,22,color,True)
        phase=c.phase(c.start+t)
        txt(d,x+741,116,LABELS[phase],21,WHITE if phase=="tracking" or col else RED,True,"rm")
        pic.paste(c.shot(c.first+i),(x+10,148))
        actual=c.index(c.start+t)
        # The left and right lower panes pin frame 44 at the same time.
        # The label changes explicitly. The physical replay above remains at 1x.
        pin=(c.capture[43]-c.start)<=t<15.
        k=43 if pin else actual
        if k>=0:
            obs=c.obs[k]
            pic.paste(c.sensor(k,"rear",372,279),(x+18,455))
            v=obs["rear"]["valid"]
            tone=TEAL if v else RED
            if pin:
                d.rectangle((x+18,455,x+389,733),outline=tone,width=2)
            h=f'后摄   /   第 {obs["seq"]} 帧'
            txt(d,x+417,475,h,21,WHITE,True)
            txt(d,x+417,514,"定格对照，仅上方继续播放" if pin else "按拍摄时刻显示",17,YELLOW if pin else MUTED)
            txt(d,x+417,571,"检出路径" if v else "路径未通过",26,tone,True)
            if pin:
                s1,s2=(("保留第 96–471 行","实测路径长约 37.8 cm") if col else
                       ("顶部线宽从 20 缩到 11 像素","整段未通过连续性检查"))
                txt(d,x+417,620,s1,19,WHITE)
                txt(d,x+417,660,s2,19,MUTED)
        else:
            txt(d,x+208,595,"相机采集已结束",20,MUTED,False,"mm")
            txt(d,x+417,488,"定时停车" if col else "视觉保护停车",23,color if col else RED,True)
            txt(d,x+417,568,"达到目标高度的帧占比",18,MUTED)
            txt(d,x+417,606,f"{c.hit:.1f}%",25,YELLOW,True)
            txt(d,x+417,656,"本局低于 80% 高度标准",17,MUTED)
        txt(d,x+417,710,f'行走时间   {min(t,c.s["stop_s"]):.2f} s',20,WHITE)
    if t<a.capture[43]-a.start:
        note="两版控制输入相同。第 44 帧会看到黑线靠近枪管的上端变窄，下方黑线仍然完整。"
    elif t<10.28:
        note="两边收到完全相同的第 44 帧。下方画面定格到 15 秒，方便比较提取结果。"
    elif t<15.:
        note="左侧在 10.28 秒开始停车。右侧只保留下方有深度、宽度和连续性支持的实测线段，原保护仍然有效。"
    elif t<18.:
        note="右侧继续沿当前相机看到的黑线走。停止采集的一侧不再显示历史帧。"
    else:
        note="右侧在 18.01 秒按计划停车，两版的高度达标帧占比均低于 80%。完整行走与高度合格分开统计。"
    txt(d,28,795,note,23,WHITE,True)
    txt(d,28,838,"绿色是后摄检出的路径。外部镜头按物理时钟原速播放，视觉到控制另有 350 ms 延迟。",18,MUTED)
    progress(d,i,n)
    return pic
