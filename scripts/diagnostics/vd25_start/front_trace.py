"""Capture rendered front-camera evidence before the hold or stop decision."""
from pathlib import Path
from unittest.mock import patch
from collections import deque
import sys
import cv2
import numpy as np

from study import OUT, TRIALS, save, folder, jobs
import rollout


def record(suite, sub, index, label="start2"):
    j = next(j for j in jobs(label,suite) if j[2]==index and j[1]==sub and (suite!="primary" or j[-1]==2))
    root = TRIALS / "trace"
    out = root / f"{label}_{sub}_{index}"
    out.mkdir(parents=True,exist_ok=True)
    frame = []
    loader = rollout.trial.ex.closed.load

    def observe(bundle):
        pipe = loader(bundle)
        import front_geometry
        import vd1_visual_front as vf
        from dual_camera_perception import camera_geometry, normalize_plane
        cls = front_geometry.BoardRearPerception
        orig = cls.process_paired_front
        def evidence(self, fm, bgr, rm, rear):
            result = orig(self,fm,bgr,rm,rear)
            try:
                g = normalize_plane(fm["ground_plane_b"])
                K,T = camera_geometry(fm)
                roi = self._front_corridor_roi(bgr.shape[:2],K,T,g)
                mask = self.last_front_diagnostic_mask
                seq = fm["sequence"]
                uv = np.asarray(result.get("waypoints_uv",[]))
                gray = cv2.cvtColor(bgr,cv2.COLOR_BGR2GRAY)
                pixels = []
                for y in (352,347,340,320,300,280,260,240):
                    x = np.where(gray[y]<59)[0]
                    if not len(x):
                        continue
                    x = int(np.median(x))
                    cloud,good = vf.intersect_pixels_with_plane(np.array([[x,y]]), K,T,g)
                    pixels.append([y,x,int(roi[y,x]),*cloud[0,:2].tolist()])
                item = dict(seq=seq,reason=result.get("reason"),valid=result["valid"],pixels=pixels,
                            uv=uv.tolist(),plate=self._front_diag,
                            width=self.real_front_max_lateral_m,
                            forward=self.config.front_max_forward_m,K=K,T=T,plane=g)
                frame.append(item)
                if seq > 34:
                    np.savez_compressed(out/f"{seq}.npz",bgr=bgr,roi=roi,mask=mask if mask is not None else [])
            except Exception as ex:
                print("recording error",ex,flush=True)
            return result
        cls.process_paired_front = evidence
        return pipe

    import os
    os.environ["R5S_NEW_ROADS"]=str(j[-1])
    with patch.object(rollout,"TRIALS",root), patch.object(rollout.trial.ex.closed,"load",observe):
        rollout.one(j)
    save(out/"frames.json",frame)
    print(len(frame))

if __name__ == "__main__":
    record(sys.argv[1],sys.argv[2],int(sys.argv[3]),sys.argv[4] if len(sys.argv)>4 else "start2")
