"""Show the exported contestant scene in Isaac Sim's native desktop viewer."""
import time

from isaacsim import SimulationApp

app = SimulationApp({"headless": False, "width": 960, "height": 720,
                     "window_width": 1280, "window_height": 900})
import omni.timeline
import omni.usd
from omni.kit.viewport.utility import get_active_viewport

path = "/preview/frames/bolt-to-tray.usdc"
try:
    context = omni.usd.get_context()
    if not context.open_stage(path):
        raise RuntimeError(f"Could not open {path}")
    for _ in range(30):
        app.update()
    viewport = get_active_viewport()
    viewport.camera_path = "/World/OrbitCamera"
    timeline = omni.timeline.get_timeline_interface()
    start = time.monotonic()
    print("READY: contestant stage and OrbitCamera loaded", flush=True)
    while app.is_running():
        timeline.set_current_time((time.monotonic() - start) % 8.0)
        app.update()
finally:
    app.close()
