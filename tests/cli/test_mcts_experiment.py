from __future__ import annotations

import csv
import io
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

from src.minidungeons.cli.mcts_experiment import mean_with_ci95, settings_for, summarize
from src.minidungeons.domain.md2_search import STANDARD
from src.minidungeons.infrastructure.paths import PROJECT_ROOT


class MctsExperimentResumeTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp_directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp_directory.cleanup)
        self.output = Path(self.temp_directory.name) / "resume.csv"

    def run_experiment(self, trials: int, *extra_args: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [
                sys.executable,
                "-m",
                "src.minidungeons.cli.mcts_experiment",
                "--trials",
                str(trials),
                "--time-limit",
                "0",
                "--workers",
                "1",
                "--personas",
                "runner",
                "--maps",
                "map01",
                "--out",
                str(self.output),
                *extra_args,
            ],
            cwd=PROJECT_ROOT,
            check=True,
            capture_output=True,
            text=True,
            encoding="utf-8",
        )

    def read_rows(self) -> list[dict[str, str]]:
        with self.output.open(newline="", encoding="utf-8") as handle:
            return list(csv.DictReader(handle))

    def test_existing_trials_are_kept_and_only_missing_trials_are_run(self) -> None:
        first = self.run_experiment(1)
        resumed = self.run_experiment(2)
        complete = self.run_experiment(2)

        self.assertIn("zapisane=0, pozostalo=1", first.stdout)
        self.assertIn("zapisane=1, pozostalo=1", resumed.stdout)
        self.assertIn("zapisane=2, pozostalo=0", complete.stdout)
        rows = self.read_rows()
        self.assertEqual(2, len(rows))
        self.assertEqual({"0", "1"}, {row["trial"] for row in rows})

    def test_rows_carry_the_conventions_and_foreign_csv_is_refused(self) -> None:
        self.run_experiment(1)
        label = self.read_rows()[0]["search_policy"]
        self.assertIn("pe=normalized;pe_portals=off;ic=mean3;fallback=visits;upe=normalized",
                      label)
        with self.output.open(encoding="utf-8") as handle:
            text = handle.read()
        self.output.write_text(text.replace(label, "ucb1+tree_terminal_only"), encoding="utf-8")
        with self.assertRaises(subprocess.CalledProcessError) as caught:
            self.run_experiment(2)
        self.assertIn("innych konwencjach", caught.exception.stderr)

    def test_restart_discards_previous_progress(self) -> None:
        self.run_experiment(2)
        restarted = self.run_experiment(1, "--restart")

        self.assertIn("zapisane=0, pozostalo=1", restarted.stdout)
        rows = self.read_rows()
        self.assertEqual(1, len(rows))
        self.assertEqual("0", rows[0]["trial"])

    def test_report_only_prints_table_without_running_new_trials(self) -> None:
        self.run_experiment(2)
        rows_before = self.read_rows()

        report = subprocess.run(
            [
                sys.executable,
                "-m",
                "src.minidungeons.cli.mcts_experiment",
                "--report-only",
                "--out",
                str(self.output),
            ],
            cwd=PROJECT_ROOT,
            check=True,
            capture_output=True,
            text=True,
            encoding="utf-8",
        )

        self.assertIn("Wczytano 2 prob z:", report.stdout)
        self.assertIn("TABELA II", report.stdout)
        self.assertEqual(rows_before, self.read_rows())

    def test_report_only_rejects_missing_results_file(self) -> None:
        missing = Path(self.temp_directory.name) / "nie-ma-takiego.csv"

        report = subprocess.run(
            [
                sys.executable,
                "-m",
                "src.minidungeons.cli.mcts_experiment",
                "--report-only",
                "--out",
                str(missing),
            ],
            cwd=PROJECT_ROOT,
            capture_output=True,
            text=True,
            encoding="utf-8",
        )

        self.assertNotEqual(0, report.returncode)
        self.assertIn("nie znaleziono pliku z wynikami", report.stderr)


class ConventionTests(unittest.TestCase):
    """Regresja: `mcts_experiment` gral w surowych konwencjach silnika (PE binarne,
    IC laczne, portale, fallback utility), wiec nie odtwarzal obowiazujacych wynikow."""

    def test_ucb1_and_our_formulas_play_in_the_standard_conventions(self) -> None:
        self.assertEqual(settings_for("ucb1"), dict(STANDARD))
        self.assertEqual(settings_for("ours"), dict(STANDARD))

    def test_paper_formulas_keep_the_pe_mode_of_their_file(self) -> None:
        self.assertEqual(settings_for("evolved"), {**STANDARD, "pe_mode": "binary"})


class Ucb1ReportTests(unittest.TestCase):
    """Tabela podsumowujaca."""

    def test_mean_with_ci95_for_constant_sample(self) -> None:
        self.assertEqual((0.25, 0.0), mean_with_ci95([0.25, 0.25, 0.25, 0.25]))

    def test_summary_uses_the_table_ii_layout(self) -> None:
        rows: list[dict[str, object]] = []
        for persona in ("runner", "monster_killer", "treasure_collector", "completionist"):
            rows.append(
                {
                    "persona": persona,
                    "monster_ratio": 0.25,
                    "potion_ratio": 0.05,
                    "treasure_ratio": 0.1,
                    "interactive_ratio": 0.2,
                    "win": 1,
                    "time_sec": 12.0,
                }
            )

        buffer = io.StringIO()
        with redirect_stdout(buffer):
            summarize(rows)
        output = buffer.getvalue()

        self.assertIn("TABELA II (srednia ± 95% CI)", output)
        self.assertIn("Metric", output)
        self.assertIn("MK", output)
        self.assertIn("TC", output)
        self.assertIn("Interactive Objects", output)
        self.assertIn("25% ± 0%", output)
        self.assertIn("12 ± 0", output)
        self.assertIn("Liczba prob (n)", output)


if __name__ == "__main__":
    unittest.main()
