"""Conditional front-view extension in an isolated simulated camera pipeline.

The original detector sees the original near field. Only the far continuation
of an already confirmed stripe may extend outside the acquisition corridor.
No previous point is converted to a mask pixel, visual command or ground truth.
"""
from contextlib import contextmanager
from unittest.mock import patch

import numpy as np
import cv2


def extend(roi, K, transform, plane, ref, limit, gray, max_width=1.14):
    if (ref is None or roi.shape!=(360,640) or gray.shape!=roi.shape
            or not np.isfinite(ref).all() or abs(limit-.8)>1.e-8):
        return roi
    x0, angle = ref
    if abs(x0-320) < 102 or abs(angle)>42:
        return roi
    # Evidence at and just beyond the near row, entirely inside the old region.
    near = np.arange(332,345)
    trend = np.tan(np.radians(angle))
    u = np.rint(x0+(340-near)*trend).astype(int)
    if u.min()<30 or u.max()>=610:
        return roi
    x = u[:,None]+np.arange(-24,25)
    g = gray[near[:,None],x].astype(float)
    patch_roi=roi[near[:,None],x]
    dark = ((g<=80)&(g < np.median(g,axis=1)[:,None]-35)&patch_roi)
    widths = dark.sum(1)
    if np.sum((widths>=2)&(widths<=18))<10:
        return roi
    # One dark stripe only. Splits or competing supports must go through
    # the original continuity and ambiguity checks, with no enlarged view.
    if np.count_nonzero((np.diff(dark.astype(int),axis=1)>0).sum(1)>1)>1:
        return roi
    mu = (x*dark).sum(1)/np.maximum(widths,1)
    delta = float(np.median((mu-u)[widths>0]))
    if abs(delta)>16:
        return roi
    # Keep the near-band and every other side completely unchanged. On the
    # far side permit a narrow continuation, never a second independent anchor.
    v = np.arange(245,330)[:,None]
    predicted = x0+delta+(340.-v)*trend
    du = np.arange(-56,57)
    cols = np.rint(predicted).astype(int)+du
    valid = (cols>=8)&(cols<632)&(np.abs(du)<=14+.42*(340-v))
    y = np.broadcast_to(v,cols.shape)[valid]
    x = cols[valid]
    from vd1_visual_front import intersect_pixels_with_plane
    ground, ok = intersect_pixels_with_plane(np.column_stack((x,y)),K,transform,plane)
    dy = abs(ground[:,1])
    add = ok & (dy<=max_width)&(dy>limit)&(ground[:,0]>=1.35)&(ground[:,0]<=2.2)
    if not add.any() or not (gray[y[add],x[add]]<80).any():
        return roi
    # Require current-image dark support crossing the actual metric boundary.
    visible = np.zeros_like(roi,dtype=np.uint8)
    visible[y,x] = ((gray[y,x]<80) & (ok & (ground[:,0]>.35)) & (dy<=max_width)).astype(np.uint8)
    n,labels,stats,_=cv2.connectedComponentsWithStats(visible)
    extension=np.zeros_like(visible)
    extension[y[add],x[add]]=1
    components = [k for k in range(1,n) if stats[k,cv2.CC_STAT_HEIGHT]>=10 and
                  np.count_nonzero((labels==k)&roi)>=16 and
                  np.count_nonzero((labels==k)&(extension>0))>=14]
    if len(components)!=1:
        return roi
    support=cv2.dilate((labels==components[0]).astype(np.uint8),np.ones((7,7),np.uint8))>0
    return roi | ((extension>0)&support)


@contextmanager
def continuation():
    import front_geometry
    cls = front_geometry.BoardRearPerception
    original = cls._front_corridor_roi
    filter_frame = cls._filtered_front

    def apply(instance, metadata, bgr):
        if bgr is None or bgr.shape!=(360,640,3):
            return filter_frame(instance,metadata,bgr)
        ref = instance.front_continuity.reference
        if ref is None or abs(ref[0]-320)<102:
            return filter_frame(instance,metadata,bgr)
        gray = cv2.cvtColor(bgr,cv2.COLOR_BGR2GRAY)
        changed = []

        def roi(shape,K,T,plane):
            previous=original(instance,shape,K,T,plane)
            result=extend(previous,K,T,plane,ref,instance.real_front_max_lateral_m,gray)
            changed.append(int(np.count_nonzero(result & ~previous)))
            return result

        with patch.object(instance,"_front_corridor_roi",roi):
            result=filter_frame(instance,metadata,bgr)
        if changed and changed[-1]:
            result.get("front_filter",{})["extra_current_pixels"]=changed[-1]
        return result

    with patch.object(cls,"_filtered_front",apply):
        yield
