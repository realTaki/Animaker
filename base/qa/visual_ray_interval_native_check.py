"""Replay exact archived Q3/e25 observation intervals, no fit or new trajectory.

External authorized private original observations remain external; no source
mesh, image, annotation, depth map or source-derived frame copied. The small
historical camera record adapter below follows the pinned MIT-0 source camera
record at ee88a21d40c3ab304bf0fdc4224425c26cc5086f/scripts/base.py, and feeds
the shared Animake calibrated Camera convention. This is not a new fitter.
"""
from pathlib import Path
import argparse,hashlib,json,time
from types import SimpleNamespace
import numpy as np
from base.fit.visual_ray_intervals import visual_ray_intervals

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()

EXPECTED={
    "fit-input/config.json":"4ad10c12db97ec38a2285487e083438b54a6871c2666b1927cef78b043a14c8b",
    "fit-input/reading.json":"9552e7667a59123ebcd43296709fd65154ccc7169759ede2ff7d29ca8c2a466a",
    "fit-input/work/cam.npy":"19a657aae596950db2169a0cb13171c965fa598a1c8cea461eb7e641e70b065b",
    "fit-input/work/masks.npy":"5682724e54327dd50775aba3a7b6ca0bd0e34f37f6ba9bf29f1f354ba94f7067",
    "augmentation-observations-private.npz":"b5ed3d6f28ae0ba6ea32d724db1b7e0410afd266710337e02faac62fd60ea59b",
    "augmentation-result-private.json":"553a301eb6d95ad8fc36192f6b586a4edc3f2f06db16b0936f3115951291351a",
}

def historical_camera(k,cfg,C):
    W,HH=cfg["size"];SC=cfg["mmPerPixel"]/1000
    D=1/C[0];K2=(len(C)-5)//2
    # Upstream saved index-centred camera; bridge expects pixel-edge-centred.
    assert np.allclose(C[2:4],[W/2-.5,HH/2-.5],rtol=0,atol=1e-12)
    t=2*np.pi*np.atleast_1d(np.asarray(k,float))/192;h=np.arange(1,K2+1)
    a=(t+(np.sin(t[:,None]*h)*C[5:5+K2]+(np.cos(t[:,None]*h)-1)*C[5+K2:]).sum(1))[0]
    ry=np.array([[np.cos(a),0,-np.sin(a)],[0,1,0],[np.sin(a),0,np.cos(a)]])
    e=C[1];rx=np.array([[1,0,0],[0,np.cos(e),-np.sin(e)],[0,np.sin(e),np.cos(e)]])
    M=rx@ry;c,d=np.cos(C[4]),np.sin(C[4])
    right=M[0]*c+M[1]*d;up=-(M[0]*d-M[1]*c);back=M[2]
    origin=back*D
    return SimpleNamespace(axes=np.stack([right,up,back]),target=origin-D*back,distance=D,span=HH*SC,size=(HH,W))


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--e24",required=True,type=Path);p.add_argument("--e25",required=True,type=Path)
    p.add_argument("--receipt",required=True,type=Path);a=p.parse_args()
    for name,digest in EXPECTED.items():
        f=(a.e24 if name.startswith("fit-input/") else a.e25)/name
        assert sha(f)==digest,name
    cfg=json.loads((a.e24/"fit-input/config.json").read_text())
    reading=json.loads((a.e24/"fit-input/reading.json").read_text())
    C=np.load(a.e24/"fit-input/work/cam.npy",allow_pickle=False)
    M=np.load(a.e24/"fit-input/work/masks.npy",mmap_mode="r",allow_pickle=False)
    k=reading["sheets"]["tail"]["frame"]
    Q=np.load(a.e25/"augmentation-observations-private.npz",allow_pickle=False)["q"]
    old=json.loads((a.e25/"augmentation-result-private.json").read_text())
    assert M.shape==(192,512,512) and Q.shape==(60,2)
    t=time.monotonic()
    rec=visual_ray_intervals(historical_camera(k,cfg,C),Q+.5,cfg["volume"]["min"],cfg["volume"]["max"],
        ((historical_camera(j,cfg,C),M[j]>0) for j in range(192)),
        step_m=.001,tolerance_px=1.,max_narrow_width_m=.012)
    tsec=time.monotonic()-t
    assert rec["total_sample_count"]==old["actual_ray_grid_samples"]
    assert rec["feasible_sample_count"]==old["feasible_samples"]
    assert len(rec["rows"])==len(old["station_provenance"])==60
    widest_error=0
    for x,y in zip(rec["rows"],old["station_provenance"]):
        assert x["sample_count"]==y["sample_count"] and x["feasible_sample_count"]==y["feasible_sample_count"]
        assert x["interval_qualified"]==y["interval_qualified"]
        assert x["feasible_intervals"]==y["feasible_intervals"], (y["rail"],y["station"])
        if x["single_width_m"] is None: assert y["single_width_mm"] is None
        else: widest_error=max(widest_error,abs(x["single_width_m"]*1000-y["single_width_mm"]))
    assert widest_error<1e-9
    out={"scope":"read-only replay of 60 exact actual archived e25 positive-ray interval observation queries; source-derived coordinates and masks stay private; no new data, source geometry, fit, or held evaluation",
         "original_private_input_SHA256":EXPECTED,
         "source_commit":"ee88a21d40c3ab304bf0fdc4224425c26cc5086f",
         "module_sha256":sha(Path(__file__).resolve().parents[1]/"fit"/"visual_ray_intervals.py"),
         "queries_exact":60,"views":rec["view_count"],
         "samples":rec["total_sample_count"],"feasible":rec["feasible_sample_count"],
         "all_interval_lists_counts_qualification_exact":True,"max_width_difference_mm":widest_error,
         "actual_narrow_interval_count":sum(x["interval_qualified"] for x in rec["rows"]),
         "historical_e25_rail_gate_pass":False,
         "historical_e25_direct_plus_inferred_coverage":[17,19],"required_per_rail":24,
         "elapsed_seconds":tsec}
    assert not a.receipt.exists()
    a.receipt.write_text(json.dumps(out,indent=2)+"\n")
    print(json.dumps(out,indent=2))
if __name__=="__main__":main()
