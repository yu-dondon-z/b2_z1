"""Optional, private-data-only replay of archived rear images on CPU.

This is passive detection, not a controller run. No field frames, pose records
or host times are exported. Only totals stratified by version are published.
"""
import sys
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np
import torch

from study import B,BASE,OUT,read,save
from near_strip import recover, REASON


def reader():
    from archives import audit
    from paths import S
    prev=None
    for r in read(BASE/"observation.json")["frames"]:
        src=S.parent/r["release"].lower()/r["run"]
        if prev!=src:
            _,fit=audit(src,B)
            prev=src
        p=src/"vision/pairs"/f"{r['seq']:08d}"
        meta=read(p/"metadata.json")
        if r["registered"]:
            T=meta["T_base_camera"]
            meta.update(unregistered_T_base_camera=T,T_base_camera=fit.corrected(T).tolist())
        z=np.load(p/"depth_m.npy",allow_pickle=False)
        im=cv2.imread(str(p/"rear_raw.png"))
        assert im.shape[:2]==z.shape and meta["sequence"]==r["seq"]
        yield r,meta,im,z


def detector():
    import board
    import front_geometry
    assert Path(board.__file__).resolve().parent==B
    src=board.Pipeline("cpu",load_actor=False).perception
    return front_geometry.BoardRearPerception(
        config=src.config,segmenter=src.segmenter,gun_mask=src.gun_mask,
        rear_centerline_mode=src.rear_centerline_mode,trailing_distance=board.LIVE_TRAILING_DISTANCE_M,
        near_body=True,max_occlusion_extension=src.max_occlusion_extension,
        rgb_flanks_without_depth=src.rgb_flanks_without_depth,
        real_max_occlusion_extension=board.LIVE_MAX_OCCLUSION_EXTENSION_M)


def compare():
    import copy
    import board
    from unittest.mock import patch
    torch.set_num_threads(3)
    cv2.setNumThreads(1)
    a,b=detector(),detector()
    total=Counter()
    c={}
    changes=[]
    with torch.inference_mode(),TemporaryDirectory() as temp:
        work=Path(temp)
        for i,(r,meta,im,z) in enumerate(reader()):
            key=(r["release"],r["phase"])
            part=c.setdefault(key,Counter())
            old=a.process_rear(copy.deepcopy(meta),im.copy(),z.copy())
            with recover(work):
                new=b.process_rear(copy.deepcopy(meta),im.copy(),z.copy())
            trials=read(work/"lower.json")
            matches=old["valid"]==new["valid"] and old["reason"]==new["reason"]
            if matches and old["valid"]:
                np.testing.assert_array_equal(old["points_b"],new["points_b"])
            if not matches:
                assert trials and not old["valid"] and old["reason"]==REASON
                changes.append(dict(release=key[0],phase=key[1],valid=new["valid"]))
            for q in (part,total):
                q.update(n=1,original_valid=int(old["valid"]),candidate_valid=int(new["valid"]),
                         original_longitudinal=int(old["reason"]==REASON),
                         attempted=int(bool(trials)),measured=int(any(t["status"]=="measured" for t in trials)),
                         changed=int(not matches))
            if (i+1)%50==0:print(i+1,total,flush=True)
    assert total["n"]==304
    result=dict(total=total,groups=[dict(release=k[0],stage=k[1],**v) for k,v in c.items()],
                changed=changes,retained_field_media=False)
    save(OUT/"results/field_rear.json",result)
    print(total)


if __name__=="__main__":
    if not (BASE/"observation.json").exists() or not (BASE.parent/"vd24_board/r5r/live_gemec5ff_full/vision").is_dir():
        sys.exit("The optional private replay is unavailable. See the aggregated field_rear.json.")
    compare()
