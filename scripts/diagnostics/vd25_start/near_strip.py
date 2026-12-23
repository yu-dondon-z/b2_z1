"""Simulation-only recovery of a *measured* lower rear strip.

Run only after the ordinary extractor rejects the longitudinal support.
Remove a tapered far end, never invent pixels, bridge a second component
or replace any depth, target, pause or stop check. No history or model pose.
"""
from contextlib import contextmanager
from unittest.mock import patch

import cv2
import numpy as np

from study import save

REASON="rear path lacks near-body longitudinal evidence"


def lower(mask, context, audit, border=8):
    """Only a single connected, unbranched, dark and depth-supported lower strip."""
    def reject(reason):
        audit["status"]=reason
        return None

    if mask.shape!=(480,640) or mask.dtype!=np.uint8 or border!=8:
        return reject("image")
    for k in ("gray","allowed_pixels","depth_m","blocked","raw_mask"):
        if k not in context or context[k].shape!=mask.shape:
            return reject("context")
    v=cv2.morphologyEx(mask,cv2.MORPH_OPEN,np.ones((13,1),np.uint8))
    _,labels,stats,_=cv2.connectedComponentsWithStats(v,connectivity=8)
    components=1+np.flatnonzero((stats[1:,3]>=24)|(stats[1:,4]>=80))
    if len(components)!=1:
        return reject("multiple or no strips")
    i=components[0]
    x,y,w,h,n=map(int,stats[i])
    # The detector masks the outer eight rows. Require continuity to the
    # last measurable row, even if a lower fragment is too small to survive
    # the opening. Never recover a path ending before a near-field gap.
    if y+h!=mask.shape[0]-border:
        return reject("bottom missing")
    if y>=96 or w>120 or n<2800 or x<36 or x+w>=604:
        return reject("extent")

    part=labels[y:y+h,x:x+w]==i
    left=part.argmax(1)
    right=w-1-part[:,::-1].argmax(1)
    width=right-left+1
    m=float(np.median(width))
    if not 8<=m<=28:
        return reject("width")
    center=.5*(left+right)+x
    u=np.rint(center).astype(int)
    rows=np.arange(h)+y
    good=((width>=.60*m)&(width<=1.55*m)&(part.sum(1)>=.78*width)
          &part[np.arange(h),u-x])
    if good.sum()<300:
        return reject("insufficient rows")
    seq=rows[good]
    gaps=np.flatnonzero(np.diff(seq)>18)
    if len(gaps)!=1:
        return reject("no single narrowed end")
    start,end=map(int,seq[gaps[0]:gaps[0]+2])
    audit.update(from_row=start,to_row=end,step=end-start,good_rows=int(good.sum()),median_width=m)
    # A real cut in the tape does not qualify. The same segment is present
    # throughout the upper narrowing. Require a clean measured lower part.
    bad=(rows>start)&(rows<end)
    keep=rows>=96
    if (end>96 or np.any(width[bad] >= .60*m) or np.min(width[bad])<.38*m
            or not good[keep].all() or keep.sum()<330):
        return reject("unsupported lower section")
    a=rows[keep]
    b=u[keep]
    if np.max(abs(np.diff(center[keep])))>3. or np.ptp(center[keep])>54:
        return reject("lateral discontinuity")
    # Reject parallel or crossing branches even if the opening removed them.
    cols=np.arange(640)
    away=abs(cols[None,:]-b[:,None])>m*.90+3
    if np.max(np.sum((mask[a]!=0)&away,axis=1))>=4:
        return reject("competing pixels")
    if not ((context["raw_mask"][a,b]>0)&(context["allowed_pixels"][a,b]!=0)
            &~context["blocked"][a,b].astype(bool)).all():
        return reject("unsupported center")
    z=context["depth_m"][a,b]
    if not (np.isfinite(z)&(z>.15)&(z<4.)).all():
        return reject("unmeasured center")
    gray=context["gray"]
    side=int(np.ceil(.80*m))+2
    dark=np.minimum(gray[a,b-side],gray[a,b+side]).astype(float)-gray[a,b].astype(float)
    if np.min(dark)<12:
        return reject("weak contrast")
    trimmed=mask.copy()
    trimmed[:96]=0
    audit.update(status="measured",first=int(a[0]),last=int(a[-1]),rows=len(a),contrast=float(np.min(dark)))
    return trimmed


@contextmanager
def recover(directory):
    import front_geometry
    import rear_near

    cls=front_geometry.BoardRearPerception
    main=cls._centerline
    events=[]

    def process(owner,*args,**kwargs):
        context=getattr(owner,"_rear_geometry_context",None)
        if context is None or not owner.near_body or owner.rear_centerline_mode!="cross_sections":
            return main(owner,*args,**kwargs)
        extract=owner._extract_centerline

        def measured(mask,config,anchor):
            try:
                return extract(mask,config,anchor)
            except ValueError as exc:
                if str(exc)!=REASON:
                    raise
                check={"reason":str(exc)}
                events.append(check)
                selected=lower(mask,context,check,owner.config.image_border_margin_px)
                if selected is None:
                    raise
                info=owner._rear_centerline_diagnostics
                result=rear_near.from_bottom(selected,context,config.waypoint_spacing_px,info)
                if result is None:
                    check["status"]="no near strip"
                    raise
                uv=result.waypoints_uv
                u,v=np.rint(uv).astype(int).T
                if (info.get("rear_near_segments")!=1 or len(u)<32 or np.min(v)<96
                        or np.ptp(v)<310 or np.max(abs(np.diff(v)))>10
                        or not (mask[v,u]>0).all() or not (context["allowed_pixels"][v,u]>0).all()):
                    check["status"]="invalid measured track"
                    raise
                check["points"]=len(u)
                info.update(rear_centerline_method="near_body_rows",rear_component_target_supported=False,
                            mask_before_cleanup_px=int(np.count_nonzero(mask)),
                            mask_after_cleanup_px=int(np.count_nonzero(result.cleaned_mask)))
                return result

        with patch.object(owner,"_extract_centerline",measured):
            return main(owner,*args,**kwargs)

    with patch.object(cls,"_centerline",process):
        yield
    save(directory/"lower.json",events)
