"""Run an HPO round: one worker per GPU on a shared study (see hex_rl.hpo.launch).

uv run --extra hpo --extra cuda --extra hexlib python scripts/launch_hpo.py --study round1 --trials 300
"""

from hex_rl.hpo.launch import main

if __name__ == "__main__":
    main()
