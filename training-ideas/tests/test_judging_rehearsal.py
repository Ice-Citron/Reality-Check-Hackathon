from __future__ import annotations

import base64
import json
import shutil
import subprocess
from pathlib import Path

import pytest

from scripts.run_judging_rehearsal import EpisodeFrames


@pytest.mark.skipif(not shutil.which("ffmpeg") or not shutil.which("ffprobe"), reason="needs FFmpeg and FFprobe")
def test_episode_frames_encode_at_simulation_rate(tmp_path: Path) -> None:
    root = Path(__file__).resolve().parents[2]
    sample = root / "reality-check-practice/starter/scripts/sample_obs"
    directory = tmp_path / "frames"
    directory.mkdir()
    frames = EpisodeFrames(directory)
    for name in ("left.jpg", "goal-left.jpg"):
        jpeg = base64.b64encode((sample / name).read_bytes()).decode()
        frames.append({"observation": {"images": {"left": jpeg}}})

    video = tmp_path / "test.mp4"
    frames.encode(video, 20)
    probe = subprocess.check_output([
        "ffprobe", "-v", "error", "-select_streams", "v:0",
        "-show_entries", "stream=codec_name,pix_fmt,r_frame_rate,nb_frames", "-of", "json", str(video),
    ])
    assert json.loads(probe)["streams"] == [
        {"codec_name": "h264", "pix_fmt": "yuv420p", "r_frame_rate": "20/1", "nb_frames": "2"},
    ]
