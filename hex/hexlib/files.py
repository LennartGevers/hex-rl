"""Networks as files that play without the code that built them.

A saved file holds the whole computation "board in, scores out"
(`torch.export`), not only the weights. So it still plays after net.py has
been changed, and an opponent can be handed out without its source code.
"""

from __future__ import annotations

import copy
import io
import json
import zipfile
from pathlib import Path

import torch
from torch.export.passes import move_to_device_pass

from .game import HexConfig

if tuple(int(part) for part in torch.__version__.split(".")[:2]) < (2, 9):
    raise ImportError(f"network files need PyTorch 2.9 or newer, this is {torch.__version__}")


def save_network(path, model: torch.nn.Module, cfg: HexConfig) -> None:
    """Write `model` (boards [B, n, n] -> scores [B, n * n]) to `path` for play.py and tournament.py."""
    frozen = copy.deepcopy(model).cpu().eval()
    example = torch.zeros(2, cfg.size, cfg.size, dtype=torch.int8)
    program = torch.export.export(frozen, (example,), dynamic_shapes=({0: torch.export.Dim("batch")},))
    buffer = io.BytesIO()  # via memory: torch.export insists on the file ending .pt2 otherwise
    torch.export.save(program, buffer, extra_files={"meta.json": json.dumps({"size": cfg.size})})
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_bytes(buffer.getvalue())


def load_network(path, device="cpu") -> tuple[torch.nn.Module, HexConfig]:
    """(network, board it was trained for) from a file written by `save_network`."""
    try:
        with zipfile.ZipFile(path) as archive:
            saved_here = any(name.endswith("extra/meta.json") for name in archive.namelist())
    except zipfile.BadZipFile:
        saved_here = False
    if not saved_here:
        raise ValueError(f"{path} is not a network saved with hexlib.save_network")
    extra = {"meta.json": ""}
    program = torch.export.load(io.BytesIO(Path(path).read_bytes()), extra_files=extra)
    if torch.device(device).type != "cpu":  # the file remembers the CPU it was saved on: `.to(device)` is not enough
        program = move_to_device_pass(program, device)
    return program.module(), HexConfig(size=json.loads(extra["meta.json"])["size"])
