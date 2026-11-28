"""Stage the licensed BFL base and benchmark fresh UR12e heads in practice v13."""

import argparse
import json
import os
from pathlib import Path

READY = ".staged"
TRUNK = "flux-3-action-base.safetensors"


def benchmark(checkpoint=None, stats_path=None) -> None:
    import time

    assert os.getuid() == os.getgid() == 10001
    import natten
    import torch
    import transformers

    from flux_action.config import PolicyConfig
    from flux_action.policy import FluxActionPolicy

    print(f"UID/GID=10001 GPU={torch.cuda.get_device_name()} torch={torch.__version__} "
          f"transformers={transformers.__version__} natten={natten.__version__} backend=flex-fna")
    device = "cuda"
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    if checkpoint is None:
        weights = Path("/weights")
        assert (weights / READY).is_file()
        config = PolicyConfig(
            action_dim=7, action_modality="action_prediction_ur12e", gripper_flip_dims=(),
            chunk_size=16, n_action_steps=16, fps=20.0, augment=False,
            trunk_weights=str(weights / TRUNK), video_vae_id=str(weights / "video_vae.safetensors"),
            text_encoder_id=str(weights / "text_encoder"), sampler="cosmos_unipc",
            num_inference_steps=4, guidance_scale=1.0, sampler_shift=5.0,
        )
        policy = FluxActionPolicy(config).to(device).eval()
    else:
        policy = FluxActionPolicy.from_pretrained(checkpoint, device=device)
        config = policy.config
        stats = json.loads(stats_path.read_text())
        assert config.action_dim == 7 and config.chunk_size == 16 and config.fps == 20
        assert config.torch_dtype == "bfloat16" and config.action_parameterization == "absolute"
        assert config.camera_keys == ("images.wrist", "images.left", "images.right")
        for name in ("action", "state"):
            assert getattr(config, f"{name}_normalization") == {k: stats[name][k] for k in ("q01", "q99")}
    prepared = policy.prepare_inference(compile=False)
    torch.cuda.synchronize()
    print(f"LOAD: {time.perf_counter() - start:.3f}s prepared_bf16={prepared} "
          f"peak_allocated_GiB={torch.cuda.max_memory_allocated()/2**30:.2f} "
          f"peak_reserved_GiB={torch.cuda.max_memory_reserved()/2**30:.2f}")
    generator = torch.Generator(device=device).manual_seed(42)
    observation = {
        camera: torch.randint(256, (1, 3, 360, 640), dtype=torch.uint8, device=device, generator=generator)
        for camera in config.camera_keys
    }
    observation.update(state=torch.zeros((1, 7), device=device), task=["Pick up the bolt and put it in the tray."])
    for run in ("cold", "warm"):
        torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        with torch.inference_mode():
            actions = policy.predict_action_chunk(observation)
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - start
        assert actions.shape == (1, 16, 7) and torch.isfinite(actions).all()
        print(f"INFERENCE {run}: {elapsed:.3f}s shape={tuple(actions.shape)} "
              f"peak_allocated_GiB={torch.cuda.max_memory_allocated()/2**30:.2f} "
              f"peak_reserved_GiB={torch.cuda.max_memory_reserved()/2**30:.2f}")
    if checkpoint is None:
        print("FLUX PROBE PASS: offline v13, fresh UR12e heads, two finite chunks (not a trained policy)")
    else:
        print("FLUX EXPORT PASS: strict offline v13 BF16 reload, train-only normalization, two finite 16x7 chunks")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--stats", type=Path)
    args = parser.parse_args()
    if (args.checkpoint is None) != (args.stats is None):
        parser.error("--checkpoint and --stats must be supplied together")
    benchmark(args.checkpoint, args.stats)
