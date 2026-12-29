"""Manual first-pass paired pixel rail measurements on actual Willow source.
Coordinates are read from the sealed source panels, not a prior mesh.
x for body rear is LOCAL to crop starting at global x=1005; body front local=global.
Head panel coordinates are native local raster. 
Widths between source drawn locks and any occluded edge are inferred; this table labels them.
"""
from pathlib import Path
import json
D=Path(__file__).resolve().parent.parent
L=[]
def add(name,source,side,rows,layer=0,thick=1,detail=""):
    # rows = y, left x, right x; y is source pixel, not physical depth
    L.append(dict(name=name,source=source,side=side,rows=rows,layer=layer,thickness_scale=thick,observation=detail or "visible outlined strand/neighbor edge where drawn; obscured rail inferred as an editable guide; 3D depth estimated separately"))
# Full rear sheet measured: seven winding principal locks, asymmetric long center and curled tips.
# Subtle overlap at neighboring source curves, not one continuous solid cap.
add("Rear | outer crest left", "body180", "rear",[(67,124,130),(89,105,123),(123,84,111),(163,85,106),(192,69,92),(226,45,78),(255,33,58),(277,30,55),(298,44,61),(322,51,73),(337,61,72),(346,58,62)],0,1.07)
add("Rear | left wave ribbon","body180","rear",[(65,131,138),(91,118,137),(127,104,132),(168,101,125),(200,79,108),(237,57,91),(269,51,90),(298,61,94),(324,72,102),(343,80,106),(358,73,92),(364,69,73)],1,1.08)
add("Rear | left inner S-lock","body180","rear",[(63,139,146),(86,134,151),(123,126,151),(162,119,150),(200,96,130),(236,85,126),(273,91,135),(307,101,142),(343,108,145),(366,106,136),(381,100,121),(386,116,119)],0,1.20)
add("Rear | centre-right sweep","body180","rear",[(62,146,153),(87,146,167),(122,148,175),(161,145,174),(199,132,166),(236,140,173),(273,122,167),(307,120,164),(343,130,175),(369,131,179),(390,134,165),(407,145,157),(416,160,163)],2,1.34)
add("Rear | centre crossing sweep","body180","rear",[(65,154,163),(88,161,182),(124,172,199),(160,168,201),(198,159,193),(238,145,190),(274,169,208),(309,177,215),(346,170,207),(370,160,187),(386,156,174),(392,145,150)],0,1.24)
add("Rear | right inner curling lock","body180","rear",[(68,162,170),(95,178,193),(129,192,213),(169,194,217),(201,197,224),(235,207,240),(266,215,245),(292,206,240),(315,188,225),(338,187,221),(354,194,218),(362,218,222)],1,1.08)
add("Rear | far right return","body180","rear",[(73,169,174),(99,187,199),(134,200,214),(170,207,227),(205,219,239),(235,229,250),(262,231,254),(282,228,247),(306,223,239),(323,214,232),(333,227,231)],0,0.95)
# Posterior lower underlocks: visibly bounded shorter tips where seen; inner root edge/depth inferred.
add("Rear underlayer | left low tip","body180","rear",[(113,95,109),(155,91,113),(196,77,100),(235,64,90),(261,58,82),(287,62,89),(308,59,87),(330,72,95),(348,87,96),(352,94,97)],-2,.82)
add("Rear underlayer | left centre","body180","rear",[(113,119,137),(158,115,139),(198,109,136),(236,105,142),(274,111,145),(307,119,147),(344,107,139),(367,105,127),(385,114,118)],-3,.86)
add("Rear underlayer | core lower long","body180","rear",[(112,146,167),(158,140,169),(201,150,173),(241,147,180),(281,143,175),(313,148,183),(350,145,188),(375,147,177),(391,148,163),(399,169,172)],-2,.91)
add("Rear underlayer | right lower","body180","rear",[(110,178,194),(153,184,201),(197,188,215),(238,197,223),(275,185,218),(308,184,215),(343,192,217),(364,207,218),(368,219,221)],-3,.8)
# Source front-body long outer locks. Source body front x=200 physical midline.
# Mostly posterior to exposed shoulders; foreground length references are deliberately not extrapolated from cropped head sheet.
add("Body flank | viewer-left outer S","body000","frontside",[(105,141,153),(138,123,143),(168,110,132),(200,102,125),(228,91,116),(257,79,105),(279,85,109),(300,80,103),(320,68,94),(338,76,96),(350,87,96),(356,75,78)],0,1.12)
add("Body flank | viewer-left inner return","body000","frontside",[(122,153,162),(154,137,153),(185,128,149),(214,116,137),(242,102,122),(264,100,118),(294,106,126),(317,96,118),(337,101,117),(343,92,96)],-1,.95)
add("Body flank | viewer-right outer S","body000","frontside",[(104,246,258),(137,256,274),(168,266,291),(199,279,305),(229,289,312),(255,294,325),(276,300,325),(295,286,314),(319,297,321),(334,302,320),(344,310,313)],0,1.12)
add("Body flank | viewer-right inner return","body000","frontside",[(123,239,250),(154,254,266),(185,258,280),(212,272,291),(242,275,297),(265,281,300),(291,275,297),(316,285,306),(332,288,300),(340,296,299)],-1,.95)
# Frontal closeup: manually read bangs from the actual 443x443 panel, not prior R coordinates.
add("Fringe | left outer temple blade","head0","front",[(65,244,254),(86,213,246),(109,193,227),(133,176,214),(157,165,201),(180,165,197),(205,180,207),(220,191,211),(232,209,212)],1,.73)
add("Fringe | left swept broad lock","head0","front",[(64,252,263),(87,231,259),(107,216,257),(130,207,246),(151,203,236),(171,207,226),(187,212,219),(194,220,222)],2,.82)
add("Fringe | centre left inward edge","head0","front",[(62,262,273),(86,245,269),(108,238,269),(131,232,257),(149,225,248),(165,238,251),(176,254,257)],3,.73)
add("Fringe | characteristic centre sweep","head0","front",[(59,270,278),(85,259,280),(108,257,282),(132,266,294),(151,279,309),(165,292,320),(173,319,322)],4,.96)
add("Fringe | right broad overlapping sweep","head0","front",[(61,280,289),(85,278,301),(109,291,313),(132,304,334),(153,320,347),(176,335,360),(193,347,362),(202,353,356)],2,.88)
add("Fringe | right outer crescent","head0","front",[(68,289,302),(87,306,318),(111,324,348),(137,343,369),(163,354,380),(187,358,380),(205,359,377),(219,353,361)],1,.74)
# Side supports drawn directly in actual profile source panels. Right profile x increases toward nose; left profile x decreases.
# Two broad crown-return surfaces per side and short ear-framing wave. These also bridge posterior/front root partition.
add("Left crown | upper side swept ribbon","head90","side",[(67,153,170),(88,130,175),(116,114,186),(145,116,205),(172,144,218),(191,185,228),(209,205,238),(228,205,231),(239,215,219)],0,1.05)
add("Left crown | rear under-sweep","head90","side",[(66,180,199),(89,193,230),(117,207,258),(144,223,282),(175,235,309),(202,251,320),(232,260,326),(256,272,324),(280,281,319),(302,282,306),(313,298,301)],0,.94)
add("Left ear | small curled return","head90","side",[(167,155,181),(193,145,174),(217,137,165),(244,135,168),(268,117,153),(282,109,137),(289,121,123)],1,.67)
add("Right crown | upper side swept ribbon","head270","side",[(65,222,237),(88,209,252),(116,196,269),(144,176,259),(171,156,231),(192,140,201),(217,143,193),(233,154,186),(243,181,184)],0,1.05)
add("Right crown | rear under-sweep","head270","side",[(61,209,218),(84,170,210),(109,142,195),(139,111,177),(168,88,159),(196,75,150),(226,65,138),(253,63,120),(279,55,105),(303,46,92),(319,57,78),(332,78,81)],0,.94)
add("Right ear | small curled return","head270","side",[(166,185,211),(189,168,195),(213,170,202),(236,183,216),(262,177,207),(281,195,214),(290,212,215)],1,.67)
# True curl rails have independent y for each boundary, not a horizontal width.
L.append(dict(name="Crown | hooked cowlick",source="head0",side="cowlick",rail_pairs=[[[274,62],[282,65]],[[263,46],[277,49]],[[261,36],[279,37]],[[267,21],[281,25]],[[280,14],[289,19]],[[297,9],[303,16]],[[312,14],[314,18]],[[324,23],[325,24]]],layer=0,thickness_scale=.70,observation="actual front hook inner/outer edges; profile establishes separate nonzero depth, not a flat front-only cutout"))
# Actual side-source outer profile at approximately matching heights. Global resized body-axis x, manually read outer silhouette and inside bridge.
depth={"source":"body270 resized global x from actual side illustration; approximate same-height profile, not lock-level correspondence", "rows":[[60,821,866],[80,779,879],[100,763,876],[130,749,859],[160,749,831],[190,735,818],[220,714,807],[246,710,803],[270,707,791],[295,704,781],[325,705,785],[350,725,782],[375,727,776],[400,735,770],[435,748,766]],"actual_calc":"z=(x-843)*1.70/(855-60)"}
rear_env={"source":"body180 native local crop x bounds; source silhouette", "rows":[[60,143,158],[80,108,189],[100,97,202],[130,83,214],[160,86,216],[190,71,232],[220,47,244],[250,31,253],[280,29,250],[310,43,240],[340,60,227],[370,83,218],[390,100,188],[420,143,165]]}
out={"format":"paired-visible-source-rails-v1","scope":"Manual measured source primary coordinates and semantic inferred lock neighbors. No source physically calibrated 3D. Depth uses actual support and visible envelope only; ambiguous depth remains explicitly a construction prior.","locks":L,"side_depth_envelope":depth,"rear_width_envelope":rear_env}
p=D/'run/source-traced-rails.json';p.write_text(json.dumps(out,indent=2));print(len(L),"locks",sum(len(a.get('rows',a.get('rail_pairs',[]))) for a in L),"paired source stations")
