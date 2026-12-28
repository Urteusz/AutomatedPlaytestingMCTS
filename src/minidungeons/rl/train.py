"""Trening MaskablePPO jednej persony na 6 mapach treningowych.

Co `--eval-every` krokow polityka (argmax, deterministyczna jak gra) gra raz kazda
mape treningowa i walidacyjna (`domain/splits.py`, te same co w GP); wynik idzie do
`curve.csv` i TensorBoardu. Mapy testowe nie graja w treningu. Opcje srodowiska ida do
`config.json` obok modelu, wiec ocena odtwarza dokladnie to srodowisko, na ktorym model
sie uczyl. `model.zip` to punkt kontrolny z najwyzsza srednia utility na walidacji;
trening konczy sie, gdy walidacja nie poprawia sie przez `--patience` ocen, a
`--timesteps` jest tylko gornym limitem. `model_last.zip` - stan po ostatnim kroku;
`--resume` go dotrenowuje.

    python -m minidungeons.rl.train --persona runner --shield 2 --generated 0.75 \
        --seed 0 --out data/results/ppo_gen_s0
"""

from __future__ import annotations

import argparse
import csv
import json
import multiprocessing as mp
import os
import sys
import time
from collections.abc import Callable
from functools import partial
from pathlib import Path

import torch
from gymnasium import spaces
from sb3_contrib import MaskablePPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor
from stable_baselines3.common.vec_env import SubprocVecEnv, VecEnv, VecEnvWrapper, VecNormalize
from torch import nn
from torch.distributions import Distribution

from minidungeons.domain.gp_fitness import TRAINING_MAP_NAMES
from minidungeons.domain.md2_search import STANDARD
from minidungeons.domain.personas import PERSONA_NAMES
from minidungeons.domain.splits import validation_maps
from minidungeons.infrastructure.paths import RESULTS_DIR
from minidungeons.rl.env import RADIUS, MiniDungeonsEnv
from minidungeons.rl.worker import serve

CURVE_FIELDS = (
    "timesteps",
    "seconds",
    "map",
    "win",
    "died",
    "utility",
    "turns",
    "monster_ratio",
    "potion_ratio",
    "treasure_ratio",
)
GAMMA = 0.995


class EgoCNN(BaseFeaturesExtractor):
    """Widok wokol bohatera: konwolucje z krokiem 2 (39 -> 5) widza cala mape, a surowe
    pola 7x7 wokol bohatera daja precyzje tam, gdzie decyduje sie ruch."""

    LOCAL = 3

    def __init__(self, observation_space: spaces.Box, features_dim: int = 256) -> None:
        super().__init__(observation_space, features_dim)
        channels = observation_space.shape[0]
        self.net = nn.Sequential(
            nn.Conv2d(channels, 32, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, 64, 3, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(64, 64, 3, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(64, 64, 3, stride=2, padding=1),
            nn.ReLU(),
            nn.Flatten(),
        )
        with torch.no_grad():
            conv_size = self.net(torch.zeros(1, *observation_space.shape)).shape[1]
        local_size = channels * (2 * self.LOCAL + 1) ** 2
        self.head = nn.Sequential(nn.Linear(conv_size + local_size, features_dim), nn.ReLU())

    def forward(self, observations: torch.Tensor) -> torch.Tensor:
        near = slice(RADIUS - self.LOCAL, RADIUS + self.LOCAL + 1)
        local = observations[:, :, near, near].flatten(1)
        return self.head(torch.cat((self.net(observations), local), dim=1))


class LightSubprocVecEnv(SubprocVecEnv):
    """`SubprocVecEnv` z workerem z `rl/worker.py`. `spawn` importuje w dziecku modul
    glowny (ten plik, a z nim torch), wiec na czas startu procesow jest on ukryty."""

    def __init__(self, env_fns: list[Callable[[], MiniDungeonsEnv]]) -> None:
        self.waiting = False
        self.closed = False
        os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")  # bufory na watek: ~0,4 GB na proces
        ctx = mp.get_context("spawn")
        self.remotes, self.work_remotes = zip(*[ctx.Pipe() for _ in env_fns], strict=True)
        self.processes = []
        main = sys.modules["__main__"]
        hidden = {name: main.__dict__.pop(name) for name in ("__spec__", "__file__")
                  if name in main.__dict__}
        main.__spec__ = None
        try:
            for work_remote, remote, env_fn in zip(self.work_remotes, self.remotes, env_fns,
                                                   strict=True):
                process = ctx.Process(target=serve, args=(work_remote, remote, env_fn),
                                      daemon=True)
                process.start()
                self.processes.append(process)
                work_remote.close()
        finally:
            main.__dict__.update(hidden)
        self.remotes[0].send(("get_spaces", None))
        observation_space, action_space = self.remotes[0].recv()
        super(SubprocVecEnv, self).__init__(len(env_fns), observation_space, action_space)


class InfoMasks(VecEnvWrapper):
    """Maski przychodza z procesow w `info` razem z obserwacja; bez tego MaskablePPO
    pyta o nie kazdy proces osobnym rundtripem przy kazdym kroku."""

    def reset(self):
        observations = self.venv.reset()
        self.masks = [info["action_mask"] for info in self.venv.reset_infos]
        return observations

    def step_wait(self):
        observations, rewards, dones, infos = self.venv.step_wait()
        resets = self.venv.reset_infos
        # po koncu epizodu proces juz zresetowal srodowisko, wiec maska jest w reset_info
        self.masks = [(reset if done else info)["action_mask"]
                      for info, reset, done in zip(infos, resets, dones, strict=True)]
        return observations, rewards, dones, infos

    def env_method(self, method_name, *args, indices=None, **kwargs):
        if method_name == "action_masks" and indices is None:
            return self.masks
        return self.venv.env_method(method_name, *args, indices=indices, **kwargs)


def env_options(model_dir: Path) -> dict:
    """Opcje srodowiska, na ktorym uczyl sie model z `model_dir`."""

    options = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
    options.pop("view", None)  # klucz z czasow, gdy byl tez widok calej planszy
    return options


def play(model: MaskablePPO, env: MiniDungeonsEnv, map_name: str) -> dict:
    """Jedna partia argmaxem; wiersz `curve.csv` bez kolumn czasu."""

    observation, info = env.reset(options={"map": map_name})
    done = False
    while not done:
        action, _ = model.predict(observation, action_masks=env.action_masks(), deterministic=True)
        observation, _, terminated, truncated, info = env.step(int(action))
        done = terminated or truncated
    metrics = info["metrics"]
    return {
        "map": map_name,
        "win": int(info["win"]),
        "died": int(info["died"]),
        "utility": env.utility(),
        "turns": info["turns"],
        "monster_ratio": metrics["monster_ratio"],
        "potion_ratio": metrics["potion_ratio"],
        "treasure_ratio": metrics["treasure_ratio"],
    }


def _mean(rows: list[dict], key: str) -> float:
    return sum(row[key] for row in rows) / len(rows)


class CurveCallback(BaseCallback):
    def __init__(self, env: MiniDungeonsEnv, every: int, path: Path, *,
                 val_maps: tuple[str, ...], patience: int, min_delta: float) -> None:
        super().__init__()
        self.env = env
        self.every = every
        self.path = path
        self.val_maps = val_maps
        self.patience = patience
        self.min_delta = min_delta
        self.next_eval = 0
        self.stale = 0  # ocen od ostatniej poprawy walidacji
        self.started = time.perf_counter()
        self.best_path = path.parent / "best.json"
        self.best = self._load_best()

    def _load_best(self) -> float:
        if not self.best_path.exists():
            return float("-inf")
        best = json.loads(self.best_path.read_text(encoding="utf-8"))
        return best.get("val_utility", float("-inf"))  # starsze runy wybieraly po treningu

    def _on_step(self) -> bool:
        if self.num_timesteps >= self.next_eval:
            self.next_eval = self.num_timesteps + self.every
            self.evaluate()
            if self.patience and self.stale >= self.patience:
                print(f"walidacja bez poprawy przez {self.stale} ocen - stop po "
                      f"{self.num_timesteps} krokach", flush=True)
                return False
        return True

    def evaluate(self) -> None:
        train = [play(self.model, self.env, name) for name in self.env.map_names]
        val = [play(self.model, self.env, name) for name in self.val_maps]
        self._append_curve(train + val)
        self._save_checkpoints(_mean(val or train, "utility"))
        for label, subset in (("train", train), ("val", val)):
            for key in ("win", "utility", "died"):
                if subset:
                    self.logger.record(f"eval_{label}/{key}", _mean(subset, key))

    def _append_curve(self, rows: list[dict]) -> None:
        elapsed = round(time.perf_counter() - self.started, 1)
        new_file = not self.path.exists()
        with self.path.open("a", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=CURVE_FIELDS)
            if new_file:
                writer.writeheader()
            for row in rows:
                writer.writerow({"timesteps": self.num_timesteps, "seconds": elapsed, **row})

    def _save_checkpoints(self, val_utility: float) -> None:
        self.model.save(self.path.parent / "model_last")
        if val_utility > self.best + self.min_delta:
            self.best = val_utility
            self.stale = 0
            self.model.save(self.path.parent / "model")
            best = {"timesteps": self.num_timesteps, "val_utility": val_utility}
            self.best_path.write_text(json.dumps(best), encoding="utf-8")
        else:
            self.stale += 1


def _max_wait(value: str) -> int | None:
    return None if value == "off" else int(value)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--persona", choices=PERSONA_NAMES, required=True)
    parser.add_argument("--timesteps", type=int, default=50_000_000,
                        help="gorny limit; trening konczy regula stopu na walidacji")
    parser.add_argument("--envs", type=int, default=12)
    parser.add_argument("--engine", choices=("native", "python"), default="native",
                        help="silnik srodowiska: C++ w jednym procesie albo Python w `--envs`"
                             " procesach (ta sama gra; kompas ma tylko Python)")
    parser.add_argument("--eval-every", type=int, default=100_000)
    parser.add_argument("--val-maps", type=int, default=30,
                        help="ile map walidacyjnych genN (domain/splits.py); 0 = wybor po treningu")
    parser.add_argument("--patience", type=int, default=20,
                        help="stop po tylu ocenach bez poprawy walidacji; 0 = bez stopu")
    parser.add_argument("--min-delta", type=float, default=0.01,
                        help="minimalny wzrost utility na walidacji liczony jako poprawa")
    parser.add_argument("--max-steps", type=int, default=500)
    parser.add_argument("--pe-portals", choices=("on", "off"), default=STANDARD["pe_portals"])
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--win-bonus", type=float, default=1.0)
    parser.add_argument("--bonus", choices=("flat", "persona"), default="flat",
                        help="persona: bonus za wyjscie razy metryka persony (MS, TO, IC)")
    parser.add_argument("--augment", action=argparse.BooleanOptionalAction, default=True,
                        help="losowe symetrie map treningowych")
    parser.add_argument("--ent-coef", type=float, default=0.02)
    parser.add_argument("--norm-reward", action=argparse.BooleanOptionalAction, default=True,
                        help="VecNormalize nagrody: kara -5 za smierc dominuje skale zwrotu")
    parser.add_argument("--max-wait", type=_max_wait, default=4,
                        help="limit czekania tam i z powrotem; 'off' wylacza maske petli")
    parser.add_argument("--shield", type=int, default=0,
                        help="glebokosc tarczy przed smiercia (0 = wylaczona)")
    parser.add_argument("--compass", action="store_true",
                        help="kanaly odleglosci do potworow, skarbow i mikstur")
    parser.add_argument("--generated", type=float, default=0.0,
                        help="udzial map z domain/mapgen.py w treningu (0-1)")
    parser.add_argument("--maps", nargs="+", default=list(TRAINING_MAP_NAMES),
                        help="mapy treningowe; domyslnie 6 map fitnessu GP")
    parser.add_argument("--resume", action="store_true",
                        help="dotrenuj model_last.zip (albo model.zip starszych runow)")
    parser.add_argument("--out", type=Path, default=RESULTS_DIR / "ppo")
    return parser.parse_args()


def _checkpoint_to_resume(out: Path) -> Path | None:
    candidates = (out / "model_last.zip", out / "model.zip")
    return next((path for path in candidates if path.exists()), None)


def _make_model(args: argparse.Namespace, vec_env: VecEnv, out: Path,
                previous: Path | None) -> MaskablePPO:
    if previous is not None:
        return MaskablePPO.load(previous, env=vec_env, device=args.device,
                                tensorboard_log=str(out / "tb"))
    return MaskablePPO(
        "CnnPolicy",
        vec_env,
        seed=args.seed,
        device=args.device,
        verbose=0,
        n_steps=512,
        batch_size=1024,
        n_epochs=4,
        gamma=GAMMA,
        ent_coef=args.ent_coef,
        policy_kwargs={"features_extractor_class": EgoCNN, "normalize_images": True},
        tensorboard_log=str(out / "tb"),
    )


def _make_vec_env(args: argparse.Namespace, maps: tuple[str, ...], options: dict) -> VecEnv:
    if args.engine == "native":
        from minidungeons.rl.native_vec import NativeVecEnv  # wymaga zbudowanego portu C++

        return NativeVecEnv(args.envs, args.persona, maps, augment=args.augment, **options)
    make_env = partial(MiniDungeonsEnv, args.persona, maps, augment=args.augment, **options)
    return InfoMasks(LightSubprocVecEnv([make_env] * args.envs))


def main() -> None:
    args = _parse_args()
    Distribution.set_default_validate_args(False)  # same kontrole argumentow, ~10% czasu
    torch.set_num_threads(1)  # siec liczy GPU, a watki CPU przeszkadzaja rownoleglym treningom
    out = args.out / args.persona
    out.mkdir(parents=True, exist_ok=True)
    options = {
        "max_steps": args.max_steps,
        "pe_portals": args.pe_portals,
        "win_bonus": args.win_bonus,
        "bonus": args.bonus,
        "max_wait": args.max_wait,
        "shield": args.shield,
        "compass": args.compass,
        "generated": args.generated,
    }
    (out / "config.json").write_text(json.dumps(options, indent=2), encoding="utf-8")
    (out / "maps.json").write_text(json.dumps(args.maps), encoding="utf-8")
    val_maps = validation_maps(args.val_maps)
    training = {"seed": args.seed, "val_maps": list(val_maps), "patience": args.patience,
                "min_delta": args.min_delta, "eval_every": args.eval_every}
    (out / "training.json").write_text(json.dumps(training, indent=2), encoding="utf-8")

    maps = tuple(args.maps)
    vec_env = _make_vec_env(args, maps, options)
    if args.norm_reward:
        vec_env = VecNormalize(vec_env, norm_obs=False, norm_reward=True, gamma=GAMMA)
    previous = _checkpoint_to_resume(out) if args.resume else None
    model = _make_model(args, vec_env, out, previous)
    callback = CurveCallback(MiniDungeonsEnv(args.persona, maps, **options),
                             args.eval_every, out / "curve.csv", val_maps=val_maps,
                             patience=args.patience, min_delta=args.min_delta)
    model.learn(args.timesteps, callback=callback, reset_num_timesteps=previous is None)
    if not (callback.patience and callback.stale >= callback.patience):
        callback.evaluate()
    vec_env.close()


if __name__ == "__main__":
    main()
