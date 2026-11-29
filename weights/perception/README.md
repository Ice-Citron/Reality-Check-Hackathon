# Perception weights

| Model | Weights | Config |
| --- | --- | --- |
| Stage A, full side views | [stage-a.safetensors](https://huggingface.co/RA-1-618/reality-check-perception-stage-a/resolve/13631ecf6b2e85646c40c991c931914030c29078/perception/stage-a.safetensors) | [stage-a.json](https://huggingface.co/RA-1-618/reality-check-perception-stage-a/resolve/13631ecf6b2e85646c40c991c931914030c29078/perception/stage-a.json) |
| Side-camera crop refiner | [side-crop.safetensors](https://huggingface.co/RA-1-618/reality-check-perception-stage-a/resolve/13631ecf6b2e85646c40c991c931914030c29078/perception/side-crop.safetensors) | [side-crop.json](https://huggingface.co/RA-1-618/reality-check-perception-stage-a/resolve/13631ecf6b2e85646c40c991c931914030c29078/perception/side-crop.json) |

For a fresh checkout, save these four files beside this README.
For a local run, set the model path from the repository root.

```sh
export RC_WEIGHTS_DIR="$PWD/weights"
```

The judge mounts this same model revision at `/weights`.
