"""The machinery behind train.py: rules, bots, matches, files, the window. No need to read it."""

from .agents import BOTS, Agent, NetAgent, make_agent
from .evaluate import play, print_table, summarize, win_rate
from .files import load_network, save_network
from .game import BLUE, RED, HexConfig, HexGame
from .vec_game import Obs, VecHex
