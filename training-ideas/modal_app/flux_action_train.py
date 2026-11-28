import sys


def match_input_dtype(_module, args, output):
    return output.to(dtype=args[0].dtype)


def training_policy(config):
    from flux_action.models.video_vae import Natten3D
    from flux_action.policy import FluxActionPolicy

    policy = FluxActionPolicy(config)
    for layer in policy.video_vae.module.modules():
        if isinstance(layer, Natten3D) and layer.qk_norm:
            layer.q_norm.register_forward_hook(match_input_dtype)
            layer.k_norm.register_forward_hook(match_input_dtype)
    return policy


if __name__ == "__main__":
    from flux_action.training.trainer import TrainConfig, Trainer

    Trainer(TrainConfig.from_file(sys.argv[1]), policy_factory=training_policy).run()
