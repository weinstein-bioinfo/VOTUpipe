"""Pipeline execution status tracking and persistence."""

from __future__ import annotations

import json
import logging
from dataclasses import asdict, dataclass
from datetime import datetime
from enum import Enum
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)


class StepState(str, Enum):
    """Execution state of a pipeline step."""
    IDLE = "idle"
    RUNNING = "running"
    SUCCESS = "success"
    ERROR = "error"


@dataclass
class StepStatusEntry:
    """Status record for a single step execution."""
    state: StepState
    started_at: Optional[str] = None
    finished_at: Optional[str] = None
    error_message: Optional[str] = None

    @classmethod
    def idle(cls) -> StepStatusEntry:
        return cls(state=StepState.IDLE)

    @classmethod
    def running(cls) -> StepStatusEntry:
        return cls(state=StepState.RUNNING, started_at=datetime.now().isoformat())

    @classmethod
    def success(cls, started_at: Optional[str] = None) -> StepStatusEntry:
        return cls(
            state=StepState.SUCCESS,
            started_at=started_at,
            finished_at=datetime.now().isoformat(),
        )

    @classmethod
    def error(cls, message: str, started_at: Optional[str] = None) -> StepStatusEntry:
        return cls(
            state=StepState.ERROR,
            started_at=started_at,
            finished_at=datetime.now().isoformat(),
            error_message=message,
        )


class PipelineStatus:
    """Persistent tracker of step execution status."""

    def __init__(self, status_path: Path):
        self.path = Path(status_path)
        self.entries: Dict[str, StepStatusEntry] = {}

    @classmethod
    def from_project(cls, project: 'VoutProject') -> PipelineStatus:  # noqa: F821
        return cls(project.status_path)

    def load(self) -> None:
        if not self.path.exists():
            self.entries = {}
            return
        try:
            data = json.loads(self.path.read_text())
            self.entries = {
                step_val: StepStatusEntry(
                    state=StepState(entry["state"]),
                    started_at=entry.get("started_at"),
                    finished_at=entry.get("finished_at"),
                    error_message=entry.get("error_message"),
                )
                for step_val, entry in data.items()
            }
        except Exception as exc:
            logger.warning("Failed to load status: %s", exc)
            self.entries = {}

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        data = {k: asdict(v) for k, v in self.entries.items()}
        self.path.write_text(json.dumps(data, indent=2))

    def set_running(self, step_value: str) -> None:
        self.entries[step_value] = StepStatusEntry.running()
        self.save()

    def set_success(self, step_value: str) -> None:
        entry = self.entries.get(step_value)
        started_at = entry.started_at if entry else None
        self.entries[step_value] = StepStatusEntry.success(started_at)
        self.save()

    def set_error(self, step_value: str, message: str) -> None:
        entry = self.entries.get(step_value)
        started_at = entry.started_at if entry else None
        self.entries[step_value] = StepStatusEntry.error(message, started_at)
        self.save()

    def get_state(self, step_value: str) -> StepState:
        entry = self.entries.get(step_value)
        return entry.state if entry else StepState.IDLE

    def reset(self) -> None:
        self.entries = {}

    def reset_steps(self, step_values: List[str]) -> None:
        for v in step_values:
            self.entries.pop(v, None)
