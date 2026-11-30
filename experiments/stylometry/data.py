import csv
import hashlib
import json
import random
import sqlite3
from pathlib import Path

import numpy as np
import torch

from experiments.strength.go import parse_sgf, point, replay
from sgfmill import boards

PREPROCESS_VERSION = 1


def save_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    temporary.replace(path)


def load_config(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def decision_arrays(sgf, fallback_rules="chinese"):
    game = parse_sgf(sgf)
    if game.size != 19:
        raise ValueError("Only 19x19 games are supported")
    # Validate the entire game, even when training samples only an early window.
    replay(game, game.rules or fallback_rules)
    board = boards.Board(19)
    black = [point(p, 19) for c, p in game.initial if c == "B"]
    white = [point(p, 19) for c, p in game.initial if c == "W"]
    if not board.apply_setup(black, white, []):
        raise ValueError("Invalid initial stones")

    def state():
        arr = np.zeros((2, 19, 19), dtype=np.uint8)
        for color, (r, c) in board.list_occupied_points():
            arr[0 if color == "b" else 1, r, c] = 1
        return arr

    planes, turns, passes = [], [], []
    for turn, (color, move) in enumerate(game.moves, 1):
        before = state() if color == "B" else None
        p = point(move, 19)
        if p is not None:
            board.play(*p, color.lower())
        if color == "B":
            loc = np.zeros((1, 19, 19), dtype=np.uint8)
            if p is not None:
                loc[0, p[0], p[1]] = 1
            planes.append(np.concatenate((before, state(), loc)))
            turns.append(turn)
            passes.append(p is None)
    if not planes:
        raise ValueError("Game has no black decisions")
    return {"planes": np.stack(planes), "turns": np.array(turns, dtype=np.int32),
            "passes": np.array(passes, dtype=np.uint8)}


def cache_game(sgf, directory, fallback_rules):
    game = parse_sgf(sgf)
    identity = game.identity()
    key = hashlib.sha256(json.dumps([PREPROCESS_VERSION, identity, game.rules, fallback_rules]).encode()).hexdigest()
    path = Path(directory)/f"{key}.npz"
    if not path.exists():
        values = decision_arrays(sgf, fallback_rules)
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(".tmp")
        with temporary.open("wb") as stream:
            np.savez_compressed(stream, **values)
        temporary.replace(path)
    return {"hash": identity, "cache": str(path)}


def index_csv(config):
    """Standalone fallback when a previous shared-data index is unavailable."""
    out = Path(config["output_dir"])
    path = out/"source.sqlite"
    if path.exists():
        raise FileExistsError("Source index already exists; use a new output_dir")
    db = sqlite3.connect(path)
    db.executescript("""
        CREATE TABLE games(uid TEXT PRIMARY KEY, player_id TEXT, rank TEXT, color TEXT,
          sgf TEXT, sequence_hash TEXT, parse_error TEXT);
        CREATE INDEX idx_player ON games(player_id);
        CREATE INDEX idx_seq ON games(sequence_hash);
    """)
    sources = sorted(Path(config["data_dir"]).glob("train_*.csv"))
    if not sources:
        raise FileNotFoundError("No train_*.csv found")
    for source in sources:
        with source.open(encoding="utf-8-sig", newline="") as stream:
            reader = csv.DictReader(stream)
            required = {"player_id", "rank", "color", "sgf_content", "game_id"}
            if not required.issubset(reader.fieldnames or []):
                raise ValueError(f"Missing CSV columns: {source}")
            batch = []
            for i, row in enumerate(reader, 1):
                error, identity = None, None
                try:
                    if not row["player_id"] or row["color"] not in ("B", "W"):
                        raise ValueError("Invalid player/color")
                    identity = parse_sgf(row["sgf_content"]).identity()
                except Exception as exc:
                    error = str(exc)
                batch.append((f"{source.name}:{i}", row["player_id"], row["rank"],
                              row["color"], row["sgf_content"], identity, error))
                if len(batch) == 2000:
                    db.executemany("INSERT INTO games VALUES (?,?,?,?,?,?,?)", batch)
                    db.commit(); batch = []
            db.executemany("INSERT INTO games VALUES (?,?,?,?,?,?,?)", batch)
            db.commit()
        print(f"indexed {source.name}", flush=True)
    db.close()
    return path


def prepare(config):
    out = Path(config["output_dir"])
    out.mkdir(parents=True, exist_ok=True)
    if (out/"manifest.json").exists():
        raise FileExistsError("Dataset already prepared; use a new output_dir")
    source = Path(config.get("source_db", ""))
    if not source.is_file():
        source = index_csv(config)
    db = sqlite3.connect(source.resolve().as_uri()+"?mode=ro", uri=True)
    db.row_factory = sqlite3.Row
    print("counting distinct black games by player", flush=True)
    # A sequential metadata pass avoids millions of random reads through the SGF-sized index.
    owners, black_games, duplicates = {}, {}, set()
    for i, row in enumerate(db.execute("""SELECT player_id,sequence_hash,color,parse_error
                                          FROM games NOT INDEXED"""), 1):
        player, identity, color, error = row
        if identity is None:
            continue
        if identity in owners and owners[identity] != player:
            duplicates.add(identity)
        owners[identity] = player
        if color == "B" and error is None:
            black_games.setdefault(player, set()).add(identity)
        if i % 100000 == 0:
            print(f"scan metadata {i:,}", flush=True)
    counts = {player: len(identities-duplicates) for player, identities in black_games.items()}
    del owners, black_games
    rng = random.Random(config["seed"])
    ordered = sorted(counts)
    rng.shuffle(ordered)
    required_eval = config["reference_games"] + max(config["query_games"])
    assignments, used, rejected = {}, set(), []

    def get_games(player, needed):
        records = list(db.execute("""SELECT uid,sgf,rank,sequence_hash FROM games
            WHERE player_id=? AND color='B' AND parse_error IS NULL ORDER BY uid""", (player,)))
        # Randomize without selecting the same complete sequence twice.
        rng.shuffle(records)
        retained, seen = [], set()
        for record in records:
            identity = record["sequence_hash"]
            if identity in seen or identity in duplicates:
                continue
            seen.add(identity)
            try:
                cached = cache_game(record["sgf"], out/"positions", config["fallback_rules"])
                retained.append({**cached, "uid": record["uid"], "rank": record["rank"]})
            except Exception as exc:
                rejected.append({"uid": record["uid"], "error": str(exc)})
            if len(retained) == needed:
                break
        return retained

    for split, limit, needed in (
        ("validation", config["validation_players"], required_eval),
        ("test", config["test_players"], required_eval),
        ("train", config["train_players"], config["train_games"]),
    ):
        group = []
        for player in ordered:
            if player in used or counts[player] < needed:
                continue
            games = get_games(player, needed)
            if len(games) != needed:
                continue
            used.add(player)
            group.append({"player_id": player, "games": games})
            print(f"prepare {split} {len(group)}/{limit}: {player}", flush=True)
            if len(group) >= limit:
                break
        if len(group) < limit:
            raise ValueError(f"Need {limit} eligible {split} players, found {len(group)}; lower configuration explicitly")
        assignments[split] = group
    db.close()
    stat = source.stat()
    manifest = {"version": PREPROCESS_VERSION, "config": config, "source": {
        "path": str(source), "bytes": stat.st_size, "mtime_ns": stat.st_mtime_ns},
        "eligible_player_counts": {"train": sum(n >= config["train_games"] for n in counts.values()),
                                   "evaluation": sum(n >= required_eval for n in counts.values())},
        "cross_player_duplicate_sequences": len(duplicates), "rejected_games": rejected,
        "splits": assignments}
    validate_manifest(manifest)
    save_json(out/"manifest.json", manifest)
    return manifest


def validate_manifest(manifest):
    seen_players, seen_games = set(), set()
    for split, players in manifest["splits"].items():
        for player in players:
            if player["player_id"] in seen_players:
                raise ValueError("Player leakage across splits")
            seen_players.add(player["player_id"])
            for game in player["games"]:
                if game["hash"] in seen_games:
                    raise ValueError("Duplicate complete game in manifest")
                seen_games.add(game["hash"])


def read_game(record):
    with np.load(record["cache"], allow_pickle=False) as values:
        return {key: values[key].copy() for key in ("planes", "turns", "passes")}


def make_batch(windows, device):
    length = max(len(w["turns"]) for w in windows)
    n = len(windows)
    planes = np.zeros((n, length, 5, 19, 19), dtype=np.float32)
    turns = np.zeros((n, length), dtype=np.float32)
    passes = np.zeros_like(turns)
    mask = np.zeros((n, length), dtype=bool)
    for i, window in enumerate(windows):
        size = len(window["turns"])
        planes[i, :size] = window["planes"]
        turns[i, :size] = window["turns"]
        passes[i, :size] = window["passes"]
        mask[i, :size] = True
    return tuple(torch.as_tensor(a, device=device) for a in (planes, turns, passes, mask))


def take_window(game, start, length):
    return {key: value[start:start+length] for key, value in game.items()}


def sample_training_batch(players, count, games_per_player, window, rng, device):
    chosen = rng.sample(players, count)
    windows = []
    for player in chosen:
        for record in rng.sample(player["games"], games_per_player):
            game = read_game(record)
            start = rng.randrange(max(1, len(game["turns"])-window+1))
            windows.append(take_window(game, start, window))
    return make_batch(windows, device)
