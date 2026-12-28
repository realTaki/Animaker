"""Matched antipodal local background veto with localized observed disagreement band."""
import numpy as np
from scipy.ndimage import distance_transform_edt
from confidence_core import S
from local_axis import support

def pair_masks(a,b):
    if a.shape!=(S,S) or b.shape!=(S,S) or a.dtype!=bool or b.dtype!=bool:
        raise ValueError("Expected two Boolean masks on the registered grid")
    if not a.any() or not b.any():
        raise ValueError("Empty registered observation")
    union=a|b;xor=a^b
    if xor.any():
        x=np.concatenate([distance_transform_edt(~b)[a&~b],distance_transform_edt(~a)[b&~a]])
        width=int(np.clip(np.ceil(np.percentile(x,75)),1,4))
        # Only background locations near both visible foreground and actual pair disagreement are uncertain.
        band=(~union)&(distance_transform_edt(~union)<=width)&(distance_transform_edt(~xor)<=width)
        observed_p75=float(np.percentile(x,75))
    else:
        band=np.zeros_like(a);width=0;observed_p75=0.
    return union,band,{"disagree":int(xor.sum()),"union":int(union.sum()),
                        "agree_fg":int((a&b).sum()),"agree_bg":int((~union).sum()),
                       "p75_disagreement_distance_px":observed_p75,"band_width_px":width,
                       "uncertain_background_pixels":int(band.sum())}

def reconstruct(masks):
    if len(masks)!=8:raise ValueError("eight ordered nominal masks")
    count=np.zeros((S,S,S),np.uint8);local_ok=np.ones_like(count,bool);band_ok=np.ones_like(local_ok)
    diag=[]
    for i in range(4):
        a,b=masks[i],masks[i+4][:,::-1];yaw=i*45
        union,band,d=pair_masks(a,b)
        count+=support(a,yaw);count+=support(b,yaw)
        local_ok&=support(union,yaw)
        band_ok&=support(union|band,yaw)
        diag.append({"axis":yaw,**d})
    strict=count==8;global75=count>=6;local75=global75&local_ok;band75=global75&band_ok
    assert not (strict&~local75).any() and not (local75&~band75).any() and not (band75&~global75).any()
    return {"strict":strict,"uniform75":global75,"local75":local75,"band75":band75},diag
