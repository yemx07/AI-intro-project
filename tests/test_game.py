"""Rule, scoring and countdown tests — no camera or model required."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from rps.game import (Match, Move, Outcome, RoundFlow, RoundPhase,  # noqa: E402
                      judge)


class JudgeTest(unittest.TestCase):
    def test_beats_table(self) -> None:
        cases = {
            (Move.ROCK, Move.SCISSORS): Outcome.WIN,
            (Move.ROCK, Move.PAPER): Outcome.LOSE,
            (Move.ROCK, Move.ROCK): Outcome.DRAW,
            (Move.PAPER, Move.ROCK): Outcome.WIN,
            (Move.PAPER, Move.SCISSORS): Outcome.LOSE,
            (Move.PAPER, Move.PAPER): Outcome.DRAW,
            (Move.SCISSORS, Move.PAPER): Outcome.WIN,
            (Move.SCISSORS, Move.ROCK): Outcome.LOSE,
            (Move.SCISSORS, Move.SCISSORS): Outcome.DRAW,
        }
        for (player, computer), expected in cases.items():
            with self.subTest(player=player, computer=computer):
                self.assertIs(judge(player, computer), expected)

    def test_symmetry(self) -> None:
        for move in Move:
            self.assertIs(judge(move, move), Outcome.DRAW)

    def test_type_check(self) -> None:
        with self.assertRaises(TypeError):
            judge("rock", Move.PAPER)  # type: ignore[arg-type]

    def test_move_labels(self) -> None:
        for move in Move:
            self.assertIs(Move.from_label(move.value), move)
            self.assertIs(Move.from_label(move.value.upper()), move)
        self.assertIsNone(Move.from_label("laser"))
        self.assertTrue(all(move.zh for move in Move))
        self.assertTrue(all(move.emoji for move in Move))


class MatchTest(unittest.TestCase):
    def test_draw_does_not_score(self) -> None:
        match = Match(best_of=3, seed=0)
        result = match.play_round(Move.ROCK, computer=Move.ROCK)
        self.assertIs(result.outcome, Outcome.DRAW)
        self.assertEqual(match.player_score, 0)
        self.assertEqual(match.computer_score, 0)
        self.assertEqual(match.rounds_played, 1)

    def test_best_of_three_finishes_at_two_wins(self) -> None:
        match = Match(best_of=3, seed=1)
        self.assertEqual(match.target_wins, 2)
        match.play_round(Move.ROCK, computer=Move.SCISSORS)   # win
        self.assertFalse(match.finished)
        match.play_round(Move.ROCK, computer=Move.SCISSORS)   # win
        self.assertTrue(match.finished)
        self.assertEqual(match.winner, "player")
        self.assertEqual(match.player_score, 2)

    def test_computer_can_win(self) -> None:
        match = Match(best_of=1, seed=2)
        match.play_round(Move.ROCK, computer=Move.PAPER)
        self.assertTrue(match.finished)
        self.assertEqual(match.winner, "computer")

    def test_round_cap_prevents_endless_match(self) -> None:
        match = Match(best_of=99, seed=3, max_rounds=4)
        for _ in range(4):
            match.play_round(Move.ROCK, computer=Move.ROCK)
        self.assertTrue(match.finished)
        self.assertEqual(match.rounds_played, 4)
        self.assertEqual(match.winner, "tie")

    def test_play_after_finish_raises(self) -> None:
        match = Match(best_of=1, seed=4)
        match.play_round(Move.PAPER, computer=Move.ROCK)
        with self.assertRaises(RuntimeError):
            match.play_round(Move.PAPER)

    def test_reset_clears_state(self) -> None:
        match = Match(best_of=3, seed=5)
        match.play_round(Move.PAPER, computer=Move.ROCK)
        match.reset()
        self.assertEqual(match.player_score, 0)
        self.assertEqual(match.rounds, [])
        self.assertIsNone(match.winner)

    def test_seeded_referee_is_reproducible(self) -> None:
        ref_a, ref_b = Match(best_of=3, seed=42), Match(best_of=3, seed=42)
        first = [ref_a.sample_computer_move() for _ in range(5)]
        second = [ref_b.sample_computer_move() for _ in range(5)]
        self.assertEqual(first, second)
        referee = Match(best_of=3, seed=7)
        moves = {referee.sample_computer_move() for _ in range(60)}
        self.assertEqual(moves, set(Move), "random referee should cover all moves")

    def test_result_row(self) -> None:
        match = Match(best_of=3, seed=6)
        result = match.play_round(Move.SCISSORS, confidence=0.9,
                                  computer=Move.PAPER)
        row = result.to_row()
        self.assertEqual(set(row), {"回合", "你", "电脑", "结果", "比分"})
        self.assertEqual(row["回合"], 1)
        self.assertEqual(row["比分"], "1 : 0")
        self.assertIn("剪刀", result.headline)

    def test_best_of_validation(self) -> None:
        with self.assertRaises(ValueError):
            Match(best_of=0)


class RoundFlowTest(unittest.TestCase):
    def test_phases_follow_the_clock(self) -> None:
        flow = RoundFlow(countdown_s=3.0, shoot_s=2.0, started_at=100.0)
        self.assertIs(flow.phase(100.5), RoundPhase.COUNTDOWN)
        self.assertIs(flow.phase(103.5), RoundPhase.SHOOT)
        self.assertIs(flow.phase(105.5), RoundPhase.RESOLVED)

    def test_countdown_numbers(self) -> None:
        flow = RoundFlow(countdown_s=3.0, started_at=10.0)
        self.assertEqual(flow.countdown_number(10.0), 3)
        self.assertEqual(flow.countdown_number(11.2), 2)
        self.assertEqual(flow.countdown_number(12.9), 1)
        self.assertEqual(flow.countdown_number(13.5), 0)

    def test_idle_before_start(self) -> None:
        flow = RoundFlow()
        self.assertIs(flow.phase(), RoundPhase.IDLE)
        self.assertEqual(flow.countdown_number(), 0)

    def test_resolve_locks_immediately(self) -> None:
        flow = RoundFlow(countdown_s=3.0, shoot_s=5.0)
        flow.start(0.0)
        self.assertIs(flow.phase(4.0), RoundPhase.SHOOT)
        flow.resolve(4.0)
        self.assertIs(flow.phase(4.0), RoundPhase.RESOLVED)
        flow.reset()
        self.assertIs(flow.phase(4.0), RoundPhase.IDLE)

    def test_progress_is_clamped(self) -> None:
        flow = RoundFlow(countdown_s=2.0, started_at=0.0)
        self.assertAlmostEqual(flow.progress(1.0), 0.5)
        self.assertEqual(flow.progress(5.0), 1.0)


if __name__ == "__main__":
    unittest.main(verbosity=2)