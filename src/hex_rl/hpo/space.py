"""The Optuna search space.

``suggest(trial, config_fields)`` returns a dict of Config overrides. Knobs
the training Config does not have yet (feature planes, auxiliary heads,
pruning, transformer) are listed in ``PLANNED`` and are only sampled once a
Config field of that name exists, so the space grows as the loop gains
features and Config.from_dict never sees unknown keys.

All ranges are GUESSES from the plan; narrow them after round 1.
"""


def _core(trial) -> dict:
    return {
        # self-play and search
        "num_simulations": trial.suggest_categorical("num_simulations", [4, 8, 16, 32]),
        "selfplay_batch": trial.suggest_categorical(
            "selfplay_batch", [16, 32, 64, 128]
        ),
        # replay and optimiser
        "buffer_capacity": trial.suggest_categorical(
            "buffer_capacity", [10_000, 30_000, 100_000, 300_000]
        ),
        "min_buffer": trial.suggest_categorical("min_buffer", [500, 2_000, 5_000]),
        "train_batch": trial.suggest_categorical("train_batch", [64, 128, 256, 512]),
        "train_steps_per_iter": trial.suggest_int(
            "train_steps_per_iter", 5, 200, log=True
        ),
        "learning_rate": trial.suggest_float("learning_rate", 1e-4, 3e-3, log=True),
        "weight_decay": trial.suggest_float("weight_decay", 1e-6, 1e-2, log=True),
        "value_loss_weight": trial.suggest_float(
            "value_loss_weight", 0.1, 3.0, log=True
        ),
    }


def _architecture(trial, fields) -> dict:
    family = "resnet"
    if "network" in fields:
        family = trial.suggest_categorical("network", ["resnet", "transformer"])
    out = {"network": family} if "network" in fields else {}
    if family == "resnet":
        out["channels"] = trial.suggest_categorical("channels", [16, 24, 32, 48, 64])
        out["num_blocks"] = trial.suggest_int("num_blocks", 1, 8)
    else:  # names follow the transformer thread; filtered against Config below
        out["d_model"] = trial.suggest_categorical("d_model", [32, 64, 96])
        out["num_layers"] = trial.suggest_int("num_layers", 1, 6)
        out["num_heads"] = trial.suggest_categorical("num_heads", [2, 4])
        out["mlp_ratio"] = trial.suggest_categorical("mlp_ratio", [2, 4])
    return out


# Knobs for mechanisms from the plan, sampled only once Config has the field.
PLANNED = {
    "use_features": lambda t: t.suggest_categorical("use_features", [False, True]),
    "prune_dead_cells": lambda t: t.suggest_categorical(
        "prune_dead_cells", [False, True]
    ),
    "aux_distance_weight": lambda t: t.suggest_float("aux_distance_weight", 0.0, 2.0),
    "aux_chain_weight": lambda t: t.suggest_float("aux_chain_weight", 0.0, 2.0),
    "symmetry_augment": lambda t: t.suggest_categorical(
        "symmetry_augment", [False, True]
    ),
    "value_mix_q": lambda t: t.suggest_float("value_mix_q", 0.0, 0.5),
    "playout_cap_fraction": lambda t: t.suggest_float("playout_cap_fraction", 0.1, 1.0),
    "curriculum_switch": lambda t: t.suggest_float("curriculum_switch", 0.0, 0.5),
}


def suggest(trial, fields) -> dict:
    """Sample one config as Config overrides; ``fields`` = Config field names."""
    fields = set(fields)
    out = _core(trial)
    out.update(_architecture(trial, fields))
    for name, sample in PLANNED.items():
        if name in fields:
            out[name] = sample(trial)
    return {k: v for k, v in out.items() if k in fields}
