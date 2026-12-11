"""Callbacks for recording comparable episode-level physics measurements."""

from __future__ import annotations

import csv
from pathlib import Path

from stable_baselines3.common.callbacks import BaseCallback


class StopAfterEpisodes(BaseCallback):
    """Count actual environment terminations, not optimizer epochs/timesteps.

    Saves one row per *completed* episode. A failed Elegant run still produces
    a terminal episode record, allowing it to be diagnosed separately.
    """

    FIELDS = (
        "algorithm", "training_seed", "episode", "timesteps",
        "episode_return", "episode_length", "terminal_step_reward",
        "final_particles", "initial_particles", "endpoint",
        "reached_final_wp", "transmission_pct",
    )

    def __init__(self, algorithm: str, seed: int, target: int, output: Path, starting_episodes: int = 0):
        super().__init__()
        if target < 1 or starting_episodes < 0 or starting_episodes >= target:
            raise ValueError("Target episode count must be positive")
        self.algorithm = algorithm
        self.seed = seed
        self.target = target
        self.output = Path(output)
        self.episodes = int(starting_episodes)
        self._file = None
        self._writer = None

    def _on_training_start(self):
        self.output.parent.mkdir(parents=True, exist_ok=True)
        self._file = self.output.open("w", newline="", encoding="utf-8")
        self._writer = csv.DictWriter(self._file, fieldnames=self.FIELDS)
        self._writer.writeheader()
        self._file.flush()

    def _on_step(self) -> bool:
        dones = self.locals.get("dones", [])
        infos = self.locals.get("infos", [])
        for done, info in zip(dones, infos):
            if not done:
                continue
            self.episodes += 1
            ep_info = info.get("episode", {})
            init = info.get("initial_number_of_particles")
            final = info.get("number_of_particles")
            end = info.get("output_file")
            reached = end == "final_WP"
            # A beam that never reaches final_WP has zero full-beamline
            # transmission, even if particles survived at an earlier element.
            transmission = (100.0 * final / init if reached and init and final is not None else 0.0)
            row = dict(
                algorithm=self.algorithm, training_seed=self.seed,
                episode=self.episodes, timesteps=self.num_timesteps,
                episode_return=ep_info.get("r", ""),
                episode_length=ep_info.get("l", ""),
                terminal_step_reward=info.get("reward", ""),
                final_particles=final, initial_particles=init,
                endpoint=end, reached_final_wp=int(reached),
                transmission_pct=transmission,
            )
            self._writer.writerow(row)
            self._file.flush()
            self.logger.record("beamline/completed_episodes", self.episodes)
            self.logger.record("beamline/transmission_pct", transmission)
            if final is not None:
                self.logger.record("beamline/terminal_particles", final)
        return self.episodes < self.target

    def _on_training_end(self):
        if self._file is not None:
            self._file.close()
            self._file = None
