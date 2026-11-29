"""Validate the frozen MiniDungeons 2 reconstructed benchmark (Stage 0)."""

from __future__ import annotations

import json
from collections import Counter, deque
from hashlib import sha256
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MAP_DIR = ROOT / "data" / "maps" / "md2" / "benchmark"
MANIFEST_PATH = MAP_DIR / "benchmark_manifest.json"
PORTAL_PAIRS_PATH = MAP_DIR / "portal_pairs.json"
ALLOWED_SYMBOLS = set("#.EXrpP^gwboM")
OBJECT_SYMBOLS = "rpgwboM"
EXPECTED_MAP_IDS = [f"map{i:02d}" for i in range(1, 12)]
NEIGHBOURS = ((-1, 0), (1, 0), (0, -1), (0, 1))


def _read_json(path: Path) -> dict:
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


def _read_rows(path: Path) -> list[str]:
    with path.open(encoding="utf-8") as handle:
        return [line.rstrip("\r\n") for line in handle if line.strip()]


def _normalized_layout_hash(rows: list[str]) -> str:
    # hash po znormalizowanych liniach, zeby koncowki CRLF nie psuly sum
    data = ("\n".join(rows) + "\n").encode("utf-8")
    return sha256(data).hexdigest()


def _positions(rows: list[str], symbol: str) -> list[list[int]]:
    return [
        [row, column]
        for row, line in enumerate(rows)
        for column, value in enumerate(line)
        if value == symbol
    ]


def _reachable(rows: list[str], start: tuple[int, int]) -> set[tuple[int, int]]:
    reached = {start}
    queue = deque([start])
    while queue:
        row, column = queue.popleft()
        for dr, dc in NEIGHBOURS:
            next_row = row + dr
            next_column = column + dc
            inside = 0 <= next_row < len(rows) and 0 <= next_column < len(rows[next_row])
            if not inside or rows[next_row][next_column] == "#":
                continue
            if (next_row, next_column) in reached:
                continue
            reached.add((next_row, next_column))
            queue.append((next_row, next_column))
    return reached


def _check_index(manifest: dict, portal_maps: dict) -> list[str]:
    """Zestaw map w manifescie, w portal_pairs i na dysku."""

    errors = []
    if manifest.get("benchmark_id") != "md2-reconstructed-v1":
        errors.append("unexpected benchmark_id")
    if sorted(manifest.get("maps", {})) != EXPECTED_MAP_IDS:
        errors.append("manifest must contain exactly map01 through map11")
    unknown_portal_maps = sorted(set(portal_maps) - set(EXPECTED_MAP_IDS))
    if unknown_portal_maps:
        errors.append(f"portal_pairs references unknown maps: {unknown_portal_maps}")
    empty_portal_maps = sorted(map_id for map_id, pairs in portal_maps.items() if not pairs)
    if empty_portal_maps:
        errors.append(
            "portal_pairs must omit maps without portals instead of empty records: "
            f"{empty_portal_maps}"
        )
    actual_layouts = sorted(path.stem for path in MAP_DIR.glob("map??.txt"))
    if actual_layouts != EXPECTED_MAP_IDS:
        errors.append(f"layout files differ from expected set: {actual_layouts}")
    return errors


def _check_layout(map_id: str, cfg: dict, rows: list[str], counter: Counter) -> list[str]:
    errors = []
    widths = {len(row) for row in rows}
    if len(rows) != cfg["rows"]:
        errors.append(f"{map_id}: rows {len(rows)} != {cfg['rows']}")
    if widths != {cfg["columns"]}:
        errors.append(f"{map_id}: row widths {sorted(widths)} != [{cfg['columns']}]")
    unknown = sorted(set(counter) - ALLOWED_SYMBOLS)
    if unknown:
        errors.append(f"{map_id}: unknown symbols {unknown}")
    if counter["E"] != 1 or counter["X"] != 1:
        errors.append(f"{map_id}: expected one E and one X")
    if _normalized_layout_hash(rows) != cfg["layout_sha256"]:
        errors.append(f"{map_id}: layout hash differs from frozen v1")
    return errors


def _check_portals(map_id: str, rows: list[str], configured_pairs: list) -> list[str]:
    errors = []
    actual_portals = sorted(_positions(rows, "P"))
    configured_portals = sorted(position for pair in configured_pairs for position in pair)
    if any(len(pair) != 2 for pair in configured_pairs):
        errors.append(f"{map_id}: every portal pair must have two endpoints")
    if len({tuple(position) for position in configured_portals}) != len(configured_portals):
        errors.append(f"{map_id}: a portal endpoint is used more than once")
    if actual_portals != configured_portals:
        errors.append(f"{map_id}: portal metadata {configured_portals} != map {actual_portals}")
    return errors


def _check_connectivity(map_id: str, rows: list[str]) -> list[str]:
    entrances = _positions(rows, "E")
    exits = _positions(rows, "X")
    rectangular = len({len(row) for row in rows}) == 1
    if len(entrances) != 1 or len(exits) != 1 or not rectangular:
        return []
    errors = []
    reached = _reachable(rows, tuple(entrances[0]))
    passable = {
        (row, column)
        for row, line in enumerate(rows)
        for column, value in enumerate(line)
        if value != "#"
    }
    if tuple(exits[0]) not in reached:
        errors.append(f"{map_id}: exit is unreachable from entrance")
    if reached != passable:
        errors.append(f"{map_id}: {len(passable - reached)} passable tiles are disconnected")
    return errors


def _summary(map_id: str, rows: list[str], counter: Counter) -> str:
    width = next(iter({len(row) for row in rows}), 0)
    return (
        f"{map_id}: {len(rows)}x{width}, "
        f"objects={sum(counter[symbol] for symbol in OBJECT_SYMBOLS)}, "
        f"portals={counter['P']}, traps={counter['^']}"
    )


def validate_benchmark() -> tuple[list[str], list[str]]:
    """Return (errors, summaries) without modifying the benchmark."""

    try:
        manifest = _read_json(MANIFEST_PATH)
    except (OSError, json.JSONDecodeError) as exc:
        return [f"cannot read {MANIFEST_PATH}: {exc}"], []
    try:
        portal_data = _read_json(PORTAL_PAIRS_PATH)
    except (OSError, json.JSONDecodeError) as exc:
        return [f"cannot read {PORTAL_PAIRS_PATH}: {exc}"], []

    manifest_maps = manifest.get("maps", {})
    portal_maps = portal_data.get("maps", {})
    errors = _check_index(manifest, portal_maps)
    summaries: list[str] = []
    for map_id in EXPECTED_MAP_IDS:
        cfg = manifest_maps.get(map_id)
        if not isinstance(cfg, dict):
            continue
        try:
            rows = _read_rows(MAP_DIR / cfg["layout"])
        except OSError as exc:
            errors.append(f"{map_id}: cannot read layout: {exc}")
            continue
        counter = Counter("".join(rows))
        errors += _check_layout(map_id, cfg, rows, counter)
        errors += _check_portals(map_id, rows, portal_maps.get(map_id, []))
        errors += _check_connectivity(map_id, rows)
        summaries.append(_summary(map_id, rows, counter))
    return errors, summaries


def main() -> int:
    errors, summaries = validate_benchmark()
    for summary in summaries:
        print(summary)
    if errors:
        print("\nSTAGE 0 VALIDATION FAILED")
        for error in errors:
            print(f"- {error}")
        return 1
    print("\nSTAGE 0 OK: md2-reconstructed-v1 is internally consistent and frozen.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
