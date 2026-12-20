"""Hex AlphaZero agent.

``from hex_rl import Config, train`` runs training from Python; ``uv run hex-rl``
does the same from the shell.
"""

# Note: binding ``train`` here shadows the ``hex_rl.train`` submodule as a package
# attribute; ``from hex_rl.train import ...`` still works as usual.
from hex_rl.train import Config, TrainResult, load_checkpoint, train

__all__ = ["Config", "TrainResult", "load_checkpoint", "main", "train"]


def main() -> None:
    from hex_rl.train import main as train_main

    train_main()
