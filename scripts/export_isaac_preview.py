# /// script
# requires-python = ">=3.11,<3.14"
# dependencies = ["mujoco[usd]==4.0.1", "numpy==2.4.6", "pillow==13.0.0", "usd-core"]
# ///
"""Export the contestant's bolt_to_tray scene and an orbit camera for Isaac Sim."""
import math
import os
from pathlib import Path
import sys

os.environ.setdefault("MUJOCO_GL", "egl")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "resources/reality-check-practice/engine"))

from mujoco.usd.exporter import USDExporter
from pxr import Gf, UsdGeom, UsdLux
from rc_engine.tasks import make_env


def main():
    env = make_env("bolt_to_tray")
    try:
        env.render = False
        env.reset(0, options={"room": "real_cell"})
        exporter = USDExporter(
            env.model, output_directory="isaac-bolt-to-tray",
            output_directory_root=str(ROOT / "output"), verbose=False,
        )
        exporter.update_scene(env.data)
        stage = exporter.stage
        UsdGeom.SetStageMetersPerUnit(stage, 1)
        dome = UsdLux.DomeLight.Define(stage, "/World/FillLight")
        dome.CreateIntensityAttr(350)
        camera = UsdGeom.Camera.Define(stage, "/World/OrbitCamera")
        camera.CreateClippingRangeAttr(Gf.Vec2f(0.01, 100))
        camera.CreateFocalLengthAttr(22)
        transform = camera.AddTransformOp()
        target = Gf.Vec3d(0.76, 0.02, 0.08)
        for frame in range(121):
            angle = math.radians(150 + 3 * frame)
            eye = target + Gf.Vec3d(math.cos(angle), math.sin(angle), 0.58)
            view = Gf.Matrix4d().SetLookAt(eye, target, Gf.Vec3d(0, 0, 1))
            transform.Set(view.GetInverse(), frame)
        stage.SetTimeCodesPerSecond(15)
        stage.SetEndTimeCode(120)
        path = Path(exporter.frames_directory) / "bolt-to-tray.usdc"
        stage.GetRootLayer().Export(str(path))
        print(path)
    finally:
        env.close()


if __name__ == "__main__":
    main()
