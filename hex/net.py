"""The network: it looks at a board and predicts how the game will end.

Input:  board [B, n, n], whole numbers: B boards at once.
        The shape comes from the training: train.py plays many games at the
        same time and passes all their boards in one call. So every
        architecture has to take [B, n, n] and answer for each board.
        +1 = my stone, -1 = the opponent's stone, 0 = empty.
        "I" am the player to move, and the board is always turned such that
        I have to connect the TOP edge with the BOTTOM edge. So the network
        never needs to know which colour it plays.
Output: value [B], one number per board: the predicted result of the game
        for the player to move. +1 = I will win, -1 = I will lose. A value
        v in between stands for a win probability of (1 + v) / 2.

Anything that keeps this input and output can replace `Net`: train.py only
ever calls `model(board)`.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class Net(nn.Module):
    """One hidden layer on the flattened board. It does not know that the board has a shape."""

    def __init__(self, size: int, hidden: int = 256):
        super().__init__()
        self.hidden = nn.Linear(size * size, hidden)
        self.value = nn.Linear(hidden, 1)
        nn.init.normal_(self.value.weight, std=0.01)  # start with (nearly) 0 for every board: "no idea"
        nn.init.zeros_(self.value.bias)

    def forward(self, board: torch.Tensor) -> torch.Tensor:
        x = board.float().flatten(1)  # [B, n * n]: every board as one long row of +1, -1 and 0
        h = F.relu(self.hidden(x))  # [B, hidden]
        return self.value(h).squeeze(1)  # [B]
