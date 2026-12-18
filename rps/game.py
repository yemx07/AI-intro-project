"""Pure game logic: moves, judging, scoring and the round timing machine.

Nothing in this module touches a camera, a model or Streamlit, which is what
makes the rules unit-testable (see ``tests/test_game.py``).
"""

from __future__ import annotations

import random
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Optional


class Move(str, Enum):
    """The three gestures, with the exact strings used as model labels."""

    ROCK = "rock"
    PAPER = "paper"
    SCISSORS = "scissors"

    @property
    def zh(self) -> str:
        return {"rock": "石头", "paper": "布", "scissors": "剪刀"}[self.value]

    @property
    def emoji(self) -> str:
        return {"rock": "✊", "paper": "✋", "scissors": "✌️"}[self.value]

    @classmethod
    def from_label(cls, label: Optional[str]) -> Optional["Move"]:
        """Map a model label to a move; unknown labels return ``None``."""
        if label is None:
            return None
        try:
            return cls(str(label).strip().lower())
        except ValueError:
            return None


class Outcome(str, Enum):
    """Result of one round from the player's point of view."""

    WIN = "win"
    LOSE = "lose"
    DRAW = "draw"

    @property
    def zh(self) -> str:
        return {"win": "你赢了", "lose": "你输了", "draw": "平局"}[self.value]


#: ``BEATS[a] == b`` means move ``a`` defeats move ``b``.
BEATS: dict[Move, Move] = {
    Move.ROCK: Move.SCISSORS,
    Move.PAPER: Move.ROCK,
    Move.SCISSORS: Move.PAPER,
}


def judge(player: Move, computer: Move) -> Outcome:
    """Standard rock-paper-scissors rules."""
    if not isinstance(player, Move) or not isinstance(computer, Move):
        raise TypeError("judge() expects two Move members")
    if player is computer:
        return Outcome.DRAW
    return Outcome.WIN if BEATS[player] is computer else Outcome.LOSE


@dataclass(frozen=True)
class RoundResult:
    """Everything shown on the result card after one round."""

    index: int
    player: Move
    computer: Move
    outcome: Outcome
    player_score: int
    computer_score: int
    confidence: float = 0.0

    @property
    def headline(self) -> str:
        return f"{self.player.emoji} {self.player.zh} vs {self.computer.emoji} {self.computer.zh} — {self.outcome.zh}"

    def to_row(self) -> dict:
        return {
            "回合": self.index,
            "你": f"{self.player.zh}",
            "电脑": f"{self.computer.zh}",
            "结果": self.outcome.zh,
            "比分": f"{self.player_score} : {self.computer_score}",
        }


@dataclass
class Match:
    """A best-of-N match.

    A draw replays the round and does not count towards ``best_of``;
    ``max_rounds`` is a safety valve so an unlucky streak cannot trap the
    player in an endless match.  When the cap is hit the higher score wins.
    """

    best_of: int = 5
    seed: Optional[int] = None
    max_rounds: int = 50
    player_score: int = 0
    computer_score: int = 0
    rounds: list[RoundResult] = field(default_factory=list)
    _rng: random.Random = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        if self.best_of < 1:
            raise ValueError("best_of must be >= 1")
        self._rng = random.Random(self.seed)

    # ---------------------------------------------------------------- state --
    @property
    def target_wins(self) -> int:
        """Wins needed to take the match (best-of-5 -> 3)."""
        return self.best_of // 2 + 1

    @property
    def rounds_played(self) -> int:
        return len(self.rounds)

    @property
    def finished(self) -> bool:
        if self.player_score >= self.target_wins or self.computer_score >= self.target_wins:
            return True
        return self.rounds_played >= self.max_rounds

    @property
    def winner(self) -> Optional[str]:
        """``"player"``, ``"computer"`` or ``None`` while the match is open."""
        if not self.finished:
            return None
        if self.player_score > self.computer_score:
            return "player"
        if self.computer_score > self.player_score:
            return "computer"
        return "tie"

    # ----------------------------------------------------------------- play --
    def sample_computer_move(self) -> Move:
        """Uniform random choice — the referee must not be predictable."""
        return self._rng.choice(list(Move))

    def play_round(self, player: Move, confidence: float = 0.0,
                   computer: Optional[Move] = None) -> RoundResult:
        """Resolve one round and update the score.

        ``computer`` may be supplied by tests; the app leaves it ``None`` so
        the referee picks randomly.
        """
        if self.finished:
            raise RuntimeError("match already finished; call reset() first")
        if computer is None:
            computer = self.sample_computer_move()

        outcome = judge(player, computer)
        if outcome is Outcome.WIN:
            self.player_score += 1
        elif outcome is Outcome.LOSE:
            self.computer_score += 1

        result = RoundResult(
            index=self.rounds_played + 1,
            player=player,
            computer=computer,
            outcome=outcome,
            player_score=self.player_score,
            computer_score=self.computer_score,
            confidence=float(confidence),
        )
        self.rounds.append(result)
        return result

    def reset(self) -> None:
        self.player_score = 0
        self.computer_score = 0
        self.rounds.clear()
        self._rng = random.Random(self.seed)

    def summary(self) -> dict:
        return {
            "best_of": self.best_of,
            "player_score": self.player_score,
            "computer_score": self.computer_score,
            "rounds": self.rounds_played,
            "finished": self.finished,
            "winner": self.winner,
        }


# ------------------------------------------------------------------ timing --
class RoundPhase(str, Enum):
    """Where a round is in its 3-2-1 countdown."""

    IDLE = "idle"
    COUNTDOWN = "countdown"
    SHOOT = "shoot"
    RESOLVED = "resolved"


@dataclass
class RoundFlow:
    """Clock-driven countdown used by both the web UI and the CLI.

    The flow is deliberately dumb: it only converts ``time.monotonic()``
    values into phases, so it can be tested with an injected clock.
    """

    countdown_s: float = 3.0
    shoot_s: float = 0.7
    started_at: Optional[float] = None
    resolved_at: Optional[float] = None

    def start(self, now: Optional[float] = None) -> None:
        self.started_at = time.monotonic() if now is None else now
        self.resolved_at = None

    def resolve(self, now: Optional[float] = None) -> None:
        """Lock the round immediately once a stable gesture is detected."""
        self.resolved_at = time.monotonic() if now is None else now

    def reset(self) -> None:
        self.started_at = None
        self.resolved_at = None

    def phase(self, now: Optional[float] = None) -> RoundPhase:
        if self.resolved_at is not None:
            return RoundPhase.RESOLVED
        if self.started_at is None:
            return RoundPhase.IDLE
        if now is None:
            now = time.monotonic()
        elapsed = now - self.started_at
        if elapsed < self.countdown_s:
            return RoundPhase.COUNTDOWN
        if elapsed < self.countdown_s + self.shoot_s:
            return RoundPhase.SHOOT
        return RoundPhase.RESOLVED

    def countdown_number(self, now: Optional[float] = None) -> int:
        """``3 -> 2 -> 1`` during the countdown, ``0`` afterwards."""
        if self.started_at is None:
            return 0
        if now is None:
            now = time.monotonic()
        remaining = self.countdown_s - (now - self.started_at)
        if remaining <= 0:
            return 0
        return max(1, int(remaining + 0.999))

    def progress(self, now: Optional[float] = None) -> float:
        """Fraction of the countdown completed in ``[0, 1]``."""
        if self.started_at is None:
            return 0.0
        if now is None:
            now = time.monotonic()
        return max(0.0, min(1.0, (now - self.started_at) / self.countdown_s))