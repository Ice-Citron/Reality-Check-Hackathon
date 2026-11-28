import json
import os
import sys
from pathlib import Path

import natten
import torch
from flux_action.training.trainer import TrainConfig, Trainer

from flux_action_train import training_policy


def heads_only(config):
    policy = training_policy(config)
    trunk, _heads = policy.get_optim_params()
    for parameter in trunk["params"]:
        parameter.requires_grad_(False)
    return policy


def main(config_path):
    config = TrainConfig.from_file(config_path)
    if config.policy["attn_mode"] == "torch":
        torch.backends.cuda.enable_cudnn_sdp(False)
    print(f"FLUX WINDOW RUNTIME: torch={torch.__version__} CUDA={torch.version.cuda} "
          f"natten={natten.__version__} device={torch.cuda.get_device_name()} "
          f"capability={torch.cuda.get_device_capability()} backend={os.environ['F3_NATTEN_BACKEND']}", flush=True)
    trainer = Trainer(config, policy_factory=heads_only)
    trainer.run()
    records = [json.loads(line) for line in Path(config.output_dir, "metrics.jsonl").read_text().splitlines()]
    (update,) = (record for record in records if "step_time" in record)
    assert update["step"] == update["windows"] == 1 and update["grad_norm"] > 0
    print(f"FLUX WINDOW PASS: {json.dumps(update)}", flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
