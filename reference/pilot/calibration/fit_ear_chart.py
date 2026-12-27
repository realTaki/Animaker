"""Transfer traced lines from the author's profile to a real, visible resting
cartilage chart (not a camera-dependent decal). The source and target used
one fixed crown calibration. Undersupported points fail rather than choosing
a neighboring hair pixel. Ear corners establish only a recorded translation
on this chart; the model mesh and validation images are never image-warped.
"""
import argparse
import json
import numpy as np
from PIL import Image
from scipy.spatial import cKDTree
from base.fit.visible_handles import registered_box, read_box

# Authored contour stations on the 492x502 registered paper profile.
# The coordinates are design measurements, not embedded reference imagery.
D=[.39,.26,.237];U=[.42,.284,.255]
S=[
 ([(269,271),(270,265),(273,259),(277,253),(281,248),(285,244.4),(288,243)], [.006,.029,.024],D),
 ([(288,243),(291,243.4),(295,246.6),(298,251),(300,256),(301.2,263),(301.3,271)], [.024,.030,.002],D),
 ([(276.8,252),(280.1,255.4),(283.4,256.8),(287,257),(290.2,255.9),(293.1,253.6)], [.017,.026,.003],U),
 ([(277.8,261),(281.2,261.7),(285.4,263.6),(289.1,267.4),(292.1,272),(293.1,278)], [.003,.030,.024],D),
 ([(293.1,278),(292.4,282),(290.5,286.1),(288,290.2),(284,293.8),(280.3,295.8)], [.024,.030,.021],D),
 ([(280.3,295.8),(277.9,296.3),(275.3,296.6),(272.5,298.7),(270.1,301.2)], [.021,.021,.002],U),
 ([(269.5,268.5),(269.9,272.2),(272,274.9),(274.7,277.5),(275.6,280.4),(274.4,283.3),(271.3,287.4),(269.1,290.4)], [.010,.032,.004],D),
]
P=[([(269,268.6),(270,263),(273,259),(277,253),(279.1,255.9),(282.5,257),(286.6,257.7),(290,256.8),(293.3,254),(296,251),(291,245),(287.6,242.4),(282.6,246.7),(274,257)], [.96,.83,.83],.86),
   ([(269.7,267.7),(272,263.5),(277.9,260.7),(283,262),(289,266),(293,273),(293.1,280),(291,287),(285,293.6),(280.3,296.1),(273,297.6),(269.1,301),(268.5,295),(269,290.1),(274,284),(276,279),(270,273)], [.95,.82,.81],.91)]

def fit(chart):
    a = np.asarray(chart)
    if a.shape != (502,492,3) or not np.issubdtype(a.dtype, np.integer):
        raise ValueError("Expected an integer RGB ear-chart capture at registered size 492x502")
    r,g,b=a.transpose((2,0,1))
    # UV-only pixels that survived real hair and skin depth testing.
    y,x=np.where((b==255)&(r<248)&(g<248))
    if len(x)<5:
        raise ValueError("No visible ear-chart support")
    tree=cKDTree(np.column_stack((x,y)))
    uv=a[y,x,:2].astype(float)/255*2.8-1.4
    def sample(point):
        # A single local offset measured between ear anchors, never a change to
        # the source/render registration, model, validation or camera.
        dist, idx=tree.query(np.asarray(point)+[-4,8],k=5)
        if dist[0]>4:
            raise ValueError(f"No visible ear surface at station {point}")
        w=1/np.maximum(.35,dist)**2
        return np.average(uv[idx],weights=w,axis=0)
    def cubic(stations):
        q=np.asarray([sample(p) for p in stations]); t=np.linspace(0,1,len(q)); c=1-t
        j=np.array([3*c*c*t,3*c*t*t]).T
        h=np.linalg.lstsq(j,q-c[:,None]**3*q[0]-t[:,None]**3*q[-1],rcond=None)[0]
        return np.vstack([q[0],h,q[-1]]).round(4).tolist()
    paths=[dict(controls=cubic(points),radii=w,color=k,strength=1) for points,w,k in S]
    regions=[dict(boundary=[sample(p).round(4).tolist() for p in poly],color=k,opacity=o,feather=.023) for poly,k,o in P]
    return dict(extent=1.4,paths=paths,regions=regions)

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("color",help="480x520 normal dressed right-profile Pilot plate")
    ap.add_argument("chart",help="same camera, ear UV diagnostic mode 5, intact depth")
    args=ap.parse_args()
    with Image.open(args.color) as rgb, Image.open(args.chart) as chart:
        if rgb.size!=(480,520) or chart.size!=rgb.size:
            raise ValueError("Expected the unaltered 480x520 Pilot fixed-camera plates")
        box=registered_box(rgb,382,412,(246,8),(492,502))
        print(json.dumps(fit(read_box(chart,box)),separators=(",",":")))

if __name__=="__main__":
    main()
