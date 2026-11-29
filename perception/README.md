# Camera pose estimator

The model takes two 640 × 360 side-camera images and six joint angles. It returns the fixture and seven fastener types in the robot base frame. Its full-image network proposes poses and its side-camera crop network refines each part.

## Offline inference

Download the full model snapshot before the run. Pass its `perception/` directory to the estimator. The configuration loads both checkpoints. [Tested model revision](https://huggingface.co/RA-1-618/reality-check-perception-stage-a/tree/95866cf0fd8c6adef40241ecb778b946db4736fe)

```python
from perception.coarse import CoarseEstimator

estimator = CoarseEstimator("/weights/perception", device="cuda")
scene = estimator.predict(obs)
bolt = scene["parts"]["bolt_m16x50"]
```

The observation uses `obs["images"]["left"]`, `obs["images"]["right"]` and `obs["proprio"]["joint_pos"]`. The scripted skill adapter is `perception.camera_poses.CameraPoses`. [Implementation notes](NOTES.md)

## Fresh-seed validation

On 150 fresh MuJoCo seeds, median / P90 position error was 7.3 / 19.2 mm. Shifting the spawn pads by 40 mm in both X and Y raised it to 9.7 / 29.2 mm. The camera-guided controller physically lifted all six parts in six further trials. It lost each detection after lift and completed zero insertions. The matched controller with true poses completed all six. [Report, seed list and per-part results](https://huggingface.co/RA-1-618/reality-check-perception-stage-a/blob/main/test-results/fresh-seeds/REPORT.md)
