"""Render synchronized paired G1 rough-course rollouts with frozen end poses."""
import argparse
from contextlib import ExitStack, contextmanager
from functools import lru_cache
import os
from pathlib import Path
import shutil
import subprocess
import sys

if sys.platform.startswith("linux") and not os.environ.get("DISPLAY"):
    os.environ.setdefault("MUJOCO_GL","egl")

import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from holosoma_baseline.g1_sim import POLICY_PATH
from rough_eval import run, surface


ROOT = Path(__file__).resolve().parent
W, H, FPS = 592, 360, 20
OUTPUT_SIZE = (2*W+24, H+154)
CN_FONT = next((str(p) for p in map(Path,(
    "C:/Windows/Fonts/msyh.ttc","/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/truetype/wqy/wqy-microhei.ttc")) if p.exists()),None)


@lru_cache(maxsize=12)
def font(size):
    for name in (CN_FONT,"DejaVuSans.ttf","arial.ttf"):
        if name:
            try:
                return ImageFont.truetype(name,size)
            except OSError:
                continue
    return ImageFont.load_default(size=size)


def label(chinese,english):
    return chinese if CN_FONT else english


class Track:
    def __init__(self,kind,seed,path):
        self.poses = []

        def record(sim):
            self.model = sim.model
            self.poses.append(sim.data.qpos.copy())

        self.result = run((kind,seed,path),on_frame=record)
        self.poses = np.asarray(self.poses)
        self.lateral = np.maximum.accumulate(np.abs(self.poses[:,1]))
        self.data = mujoco.MjData(self.model)
        self.model.vis.global_.offwidth = max(W,self.model.vis.global_.offwidth)
        self.model.vis.global_.offheight = max(H,self.model.vis.global_.offheight)


@contextmanager
def writer(path):
    path.parent.mkdir(parents=True,exist_ok=True)
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg:
        proc = subprocess.Popen([ffmpeg,"-hide_banner","-loglevel","error","-y","-f","rawvideo",
                                 "-pix_fmt","rgb24","-s",f"{OUTPUT_SIZE[0]}x{OUTPUT_SIZE[1]}",
                                 "-r",str(FPS),"-i","-","-an","-c:v","libx264","-preset","fast",
                                 "-crf","19","-pix_fmt","yuv420p","-movflags","+faststart",str(path)],
                                stdin=subprocess.PIPE)
        try:
            yield lambda img: proc.stdin.write(img.tobytes())
        finally:
            proc.stdin.close()
            if proc.wait() != 0:
                raise RuntimeError("ffmpeg failed to finish the comparison")
    else:
        import cv2
        video = cv2.VideoWriter(str(path),cv2.VideoWriter_fourcc(*"mp4v"),FPS,OUTPUT_SIZE)
        if not video.isOpened():
            raise RuntimeError("Cannot open OpenCV MP4 writer")
        try:
            yield lambda img: video.write(np.asarray(img)[:,:,::-1])
        finally:
            video.release()


def centerline(scene,support):
    """Visual guide only. Nothing is added to the physical models."""
    for x in np.arange(-1.,6.,.35):
        a = np.array((x,0.,support(x,0)+.008))
        end = x+.16
        b = np.array((end,0.,support(end,0)+.008))
        if abs(a[2]-b[2])>.025:
            continue
        geom = scene.geoms[scene.ngeom]
        mujoco.mjv_initGeom(geom,mujoco.mjtGeom.mjGEOM_CAPSULE,np.zeros(3),np.zeros(3),
                            np.eye(3).ravel(),np.array([.78,.86,.73,1.],np.float32))
        mujoco.mjv_connector(geom,mujoco.mjtGeom.mjGEOM_CAPSULE,.011,a,b)
        scene.ngeom += 1


def render(kind,seed,candidate,candidate_name,emit,baseline=POLICY_PATH,baseline_name=None):
    tracks = [Track(kind,seed,baseline),Track(kind,seed,candidate)]
    _,_,support,geometry,_ = surface(kind,seed)
    if kind == "stairs":
        description = label("连续台阶","Three-step staircase")
        detail = " / ".join(f"{h*100:.1f}" for h in geometry["riser_heights_m"])+" cm"
    else:
        description = label("横坡","Cross slope")
        detail = f'{geometry["slope_deg"]:+.1f}°'
    titles = [baseline_name or "Holosoma  /  "+label("原始步态","original"),candidate_name]
    camera = mujoco.MjvCamera()
    camera.azimuth, camera.elevation = 116.,-21.
    opts = mujoco.MjvOption()
    opts.geomgroup[:] = (0,1,0,0,0,1)
    opts.sitegroup[:] = 0
    with ExitStack() as stack:
        renderers = [stack.enter_context(mujoco.Renderer(t.model,H,W)) for t in tracks]
        for frame in range(round(11.5*FPS)):
            tick = round((frame+1)*50/FPS)
            indices = [min(tick,len(t.poses)-1) for t in tracks]
            points = np.asarray([t.poses[i,:3] for t,i in zip(tracks,indices)])
            # Both panels use identical world-space optics and camera center.
            camera.lookat[:] = (*np.mean(points[:,:2],axis=0),.72+max(support(*p[:2]) for p in points))
            camera.distance = 3.45 + .80*np.linalg.norm(points[0,:2]-points[1,:2])
            img = Image.new("RGB",OUTPUT_SIZE,(20,27,33))
            draw = ImageDraw.Draw(img)
            draw.text((12,6),description+"    "+detail,font=font(23),fill="#f2f4ef")
            draw.text((OUTPUT_SIZE[0]-12,9),f"seed {seed}    |    t = {tick/50:.2f} s",
                      font=font(18),fill="#d4dedb",anchor="ra")
            when = tick/50
            phase = (label("起步准备","Stand") if when<=.5 else label("直行","Forward · 0.55 m/s")
                     if when<=7.5 else label("原地转向","Turn in place") if when<=9.5 else label("停车","Stop"))
            for j,(t,i,renderer) in enumerate(zip(tracks,indices,renderers)):
                x0 = 8+j*(W+8)
                t.data.qpos[:] = t.poses[i]
                mujoco.mj_forward(t.model,t.data)
                renderer.update_scene(t.data,camera=camera,scene_option=opts)
                centerline(renderer.scene,support)
                img.paste(Image.fromarray(renderer.render()),(x0,76))
                draw.text((x0+3,46),titles[j],font=font(18),fill="#f2f4ef")
                fell = t.result["fallen"] and i==len(t.poses)-1
                upright = label("未跌倒","Upright")
                status = (label("跌倒","Fall")+f" @ {i/50:.2f} s") if fell else upright
                draw.text((x0+W-3,48),status,font=font(15),fill="#ff988d" if fell else "#a8dab6",anchor="ra")
                y0 = H+83
                position = float(t.poses[i,0]-t.poses[0,0])
                line = label("前进","Progress")+f"  {position:.2f} m      "+label("最大侧漂","Max |y|")+f"  {t.lateral[i]:.2f} m"
                draw.text((x0+3,y0),line,font=font(17),fill="#eef0eb")
                passed = t.result["passed"]
                result = label("全程通过","Full run passed") if passed else label("全程未通过","Full run failed")
                draw.text((x0+3,y0+32),phase+"    /    "+result,font=font(14),
                          fill="#a8dab6" if passed else "#f2b49b")
            emit(img)
    for title,t in zip(titles,tracks):
        print(kind,seed,title,"passed",t.result["passed"],"fallen",t.result["fallen"],
              "progress",round(t.result["forward_distance_m"],3),
              "max_lateral",round(t.result["max_lateral_error_m"],3),flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate",type=Path,required=True,help="Candidate controller JSON or ONNX")
    parser.add_argument("--baseline",type=Path,default=POLICY_PATH,help="Controller on the left")
    parser.add_argument("--baseline-label",help="Human-readable name for the left panel")
    parser.add_argument("--label",default=None,help="Human-readable name for the right panel")
    parser.add_argument("--seed",type=int,default=103)
    parser.add_argument("--cases",nargs="+",choices=("cross_slope","stairs"),default=("cross_slope","stairs"))
    parser.add_argument("--out",required=True,type=Path)
    args = parser.parse_args()
    if args.out.suffix.lower()!=".mp4":
        parser.error("--out must be an MP4 file")
    with writer(args.out) as emit:
        for kind in args.cases:
            render(kind,args.seed,args.candidate,args.label or args.candidate.stem,emit,
                   args.baseline,args.baseline_label)
    print(args.out,flush=True)


if __name__ == "__main__":
    main()
