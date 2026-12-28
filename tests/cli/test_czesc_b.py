from __future__ import annotations

import fnmatch
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]


sys.path.insert(0, str(ROOT / "scripts"))

import czesc_b  # noqa: E402


class TaskListTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tasks = czesc_b.build_tasks()

    def test_names_are_unique_and_inputs_exist(self) -> None:
        names = [task.name for task in self.tasks]
        self.assertEqual(len(names), len(set(names)))
        for task in self.tasks:
            self.assertLessEqual(set(task.needs), set(names), task.name)

    def test_pipeline_produces_every_arm_of_the_report(self) -> None:
        from raport import czesc_b as report

        outputs = {Path(task.command[task.command.index("--out") + 1])
                   for task in self.tasks if "--out" in task.command}
        stems = {path.relative_to(czesc_b.RESULTS_DIR).as_posix().removesuffix(".csv")
                 for path in outputs}
        arms = [stem for gen, _ in report.SPLIT_ARMS.values() for stem in gen]
        arms += [stem for patterns in report.LOOKAHEAD_ARMS.values() for stem in patterns]
        for pattern in arms:
            self.assertTrue(fnmatch.filter(stems, pattern), pattern)


class SchedulerTests(unittest.TestCase):
    def setUp(self) -> None:
        self.directory = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.running = 0
        self.peak = 0
        self.enterContext(mock.patch.object(czesc_b, "LOG_FILE", self.directory / "log"))
        self.enterContext(mock.patch.object(czesc_b, "start", self.fake_start))
        self.enterContext(mock.patch.object(czesc_b.time, "sleep"))
        self.enterContext(mock.patch("builtins.print"))

    def fake_start(self, task) -> mock.Mock:
        """Zadanie `zle*` konczy sie bledem, pozostale zapisuja swoj plik."""

        self.running += 1
        self.peak = max(self.peak, self.running)
        polls = iter([None, 1 if task.name.startswith("zle") else 0])

        def poll():
            code = next(polls)
            if code is not None:
                self.running -= 1
                if code == 0:
                    (self.directory / task.name).touch()
            return code

        return mock.Mock(poll=poll)

    def task(self, name: str, *needs: str, **options):
        return czesc_b.Task(name, [], (self.directory / name).exists, needs, **options)

    def test_failed_task_skips_only_its_dependents(self) -> None:
        tasks = [self.task("zle"), self.task("po_zlym", "zle"), self.task("a"),
                 self.task("b", "a")]
        self.assertFalse(czesc_b.run(tasks, cores=4, gpu_slots=1))
        self.assertTrue((self.directory / "b").exists())
        self.assertFalse((self.directory / "po_zlym").exists())

    def test_gpu_slots_limit_parallel_trainings(self) -> None:
        tasks = [self.task(f"t{index}", gpu=True) for index in range(5)]
        self.assertTrue(czesc_b.run(tasks, cores=8, gpu_slots=2))
        self.assertEqual(self.peak, 2)

    def test_finished_training_moves_to_its_place(self) -> None:
        partial, target = self.directory / "w_toku", self.directory / "ppo" / "runner"
        partial.mkdir()
        (partial / "model.zip").touch()
        task = czesc_b.Task("t", [], (target / "model.zip").exists, partial=(partial, target))
        self.assertFalse(czesc_b.finish(task, 1))
        self.assertTrue(partial.exists())
        self.assertTrue(czesc_b.finish(task, 0))
        self.assertFalse(partial.exists())


if __name__ == "__main__":
    unittest.main()
