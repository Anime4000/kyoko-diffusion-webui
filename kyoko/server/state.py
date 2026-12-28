"""Progress of the current run. Written by the generating thread, read by the progress request.

Ported from AUTOMATIC1111/stable-diffusion-webui modules/shared_state.py, api/api.py (AGPL-3.0).
"""

from __future__ import annotations

import datetime
import time

from kyoko.engine.pipeline import Monitor


class State(Monitor):
    def __init__(self):
        self.job = ""
        self.job_count = 0
        self.job_no = 0
        self.job_timestamp = "0"
        self.sampling_step = 0
        self.sampling_steps = 0
        self.stop = False
        self.started = time.time()
        self.preview = None

    def begin(self, job: str, job_count: int, steps: int):
        self.job, self.job_no = job, 0
        self.sampling_step, self.sampling_steps = 0, steps
        self.job_timestamp = datetime.datetime.now().strftime("%Y%m%d%H%M%S")
        self.stop = False
        self.preview = None
        self.started = time.time()
        self.job_count = job_count  # last: this makes the run visible

    def end(self):
        self.job, self.job_count, self.preview = "", 0, None

    # --- Monitor ----------------------------------------------------------------------------------

    def interrupted(self):
        return self.stop

    def pass_started(self, steps):
        self.sampling_step, self.sampling_steps = 0, steps

    def step(self, i, preview):
        self.sampling_step, self.preview = i, preview

    def pass_done(self):
        self.job_no += 1
        self.sampling_step = 0

    # --- answers ----------------------------------------------------------------------------------

    def as_dict(self) -> dict:
        return {
            "skipped": False, "interrupted": self.stop, "stopping_generation": False, "job": self.job,
            "job_count": self.job_count, "job_timestamp": self.job_timestamp, "job_no": self.job_no,
            "sampling_step": self.sampling_step, "sampling_steps": self.sampling_steps,
        }

    def progress(self) -> tuple[float, float]:
        """(0 to 1, seconds left)"""
        count = self.job_count
        if count == 0:
            return 0, 0
        progress = 0.01 + self.job_no / count
        if self.sampling_steps > 0:
            progress += self.sampling_step / self.sampling_steps / count
        elapsed = time.time() - self.started
        return min(progress, 1), elapsed / progress - elapsed
