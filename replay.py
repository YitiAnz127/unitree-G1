"""Replay one G1 evaluation episode in MuJoCo or save its actual frames to MP4."""
import argparse
from contextlib import ExitStack
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

from courses import CASES


class WindowClosed(Exception):
    pass


def position_camera(camera, sim):
    x, y, z = sim.data.qpos[:3]
    camera.lookat[:] = (x + 0.65, y, z - 0.18)


def set_view(camera, options, sim):
    camera.distance, camera.azimuth, camera.elevation = 3.7, 110.0, -21.0
    # Visual links are group 1; course geometry and the floor use group 5.
    options.geomgroup[:] = (0, 1, 0, 0, 0, 1)
    options.sitegroup[:] = 0
    position_camera(camera, sim)


class Replay:
    width, height, fps = 848, 480, 25

    def __init__(self, output, stack):
        self.output = output
        self.stack = stack
        self.viewer = self.renderer = None
        self.frames = self.ticks = 0

    def _open_video(self, sim):
        import mujoco

        self.output.parent.mkdir(parents=True, exist_ok=True)
        sim.model.vis.global_.offwidth = max(self.width, sim.model.vis.global_.offwidth)
        sim.model.vis.global_.offheight = max(self.height, sim.model.vis.global_.offheight)
        self.renderer = mujoco.Renderer(sim.model, self.height, self.width)
        self.stack.callback(self.renderer.close)
        self.camera, self.options = mujoco.MjvCamera(), mujoco.MjvOption()
        set_view(self.camera, self.options, sim)
        ffmpeg = shutil.which("ffmpeg")
        if ffmpeg:
            encoder = subprocess.Popen(
                [ffmpeg, "-hide_banner", "-loglevel", "error", "-y", "-f", "rawvideo",
                 "-pix_fmt", "rgb24", "-s", f"{self.width}x{self.height}", "-r",
                 str(self.fps), "-i", "-", "-an", "-c:v", "libx264", "-preset", "fast",
                 "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(self.output)],
                stdin=subprocess.PIPE,
            )

            def finish():
                encoder.stdin.close()
                if encoder.wait() != 0:
                    raise RuntimeError("ffmpeg could not finish encoding the video")

            self.stack.callback(finish)
            self.write_frame = lambda rgb: encoder.stdin.write(rgb.tobytes())
        else:
            import cv2

            encoder = cv2.VideoWriter(str(self.output), cv2.VideoWriter_fourcc(*"mp4v"),
                                      self.fps, (self.width, self.height))
            if not encoder.isOpened():
                raise RuntimeError("Cannot open MP4 writer. Install ffmpeg or OpenCV with MP4 support.")
            self.stack.callback(encoder.release)
            self.write_frame = lambda rgb: encoder.write(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))

    def __call__(self, sim, command, estimate):
        self.ticks += 1
        if self.output is not None:
            # Evaluator calls this at 50 Hz; a frame every second tick gives real-time 25 fps.
            if self.ticks % 2 == 0:
                return
            if self.renderer is None:
                self._open_video(sim)
            position_camera(self.camera, sim)
            self.renderer.update_scene(sim.data, camera=self.camera, scene_option=self.options)
            self.write_frame(self.renderer.render())
            self.frames += 1
            return

        if self.viewer is None:
            import mujoco.viewer

            self.viewer = self.stack.enter_context(mujoco.viewer.launch_passive(
                sim.model, sim.data, show_left_ui=False, show_right_ui=False))
            with self.viewer.lock():
                set_view(self.viewer.cam, self.viewer.opt, sim)
            self.wall_start = time.monotonic() - float(sim.data.time)
        if not self.viewer.is_running():
            raise WindowClosed
        with self.viewer.lock():
            position_camera(self.viewer.cam, sim)
        self.viewer.sync()
        time.sleep(max(0., self.wall_start + sim.data.time - time.monotonic()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=CASES, default="indoor")
    parser.add_argument("--seed", type=int, default=1001)
    parser.add_argument("--gait", type=Path, help="Path to a gait ONNX or a G1 feedback-controller JSON")
    parser.add_argument("--vision", type=Path, help="Path to the terrain perception ONNX")
    parser.add_argument("--video", type=Path, help="MP4 path; otherwise open an interactive viewer")
    args = parser.parse_args()
    if args.video and args.video.suffix.lower() != ".mp4":
        parser.error("--video requires an .mp4 filename")
    if sys.platform.startswith("linux") and not os.getenv("DISPLAY"):
        if args.video:
            os.environ.setdefault("MUJOCO_GL", "egl")
        else:
            parser.error("No display found. Use --video recording.mp4 for offscreen replay.")
    from evaluate import DEFAULT_GAIT, run_case

    with ExitStack() as stack:
        replay = Replay(args.video, stack)
        try:
            result = run_case(args.case, args.seed, args.gait or DEFAULT_GAIT,
                              args.vision, mode="learned", on_frame=replay)
        except WindowClosed:
            return
    print(f"passed={result['passed']} unsafe={result['unsafe']} time={result['time_s']:.2f}s "
          f"goal_error={result['goal_error_m']:.3f}m")
    if args.video:
        if replay.frames == 0:
            raise RuntimeError("The evaluator delivered no frames.")
        print(f"Saved {replay.frames} frames ({replay.frames / replay.fps:.2f} s) to {args.video}")


if __name__ == "__main__":
    main()
