import collections
import csv
import hashlib
import json
import os
from pathlib import Path
import random
import sqlite3
import tempfile
import time
from .go import parse_sgf

RANKS = ["D","C","B","A","1D","2D","3D","4D","5D","6D"]

def save(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False)
    # Editors/indexers can briefly hold a Windows file without FILE_SHARE_DELETE.
    # Keep the old JSON intact, retry only sharing/access errors, and avoid a
    # shared .tmp filename that can itself be opened by a file watcher.
    descriptor, name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    temporary = Path(name)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
            stream.write(payload)
        for attempt in range(12):
            try:
                temporary.replace(path)
                break
            except PermissionError as error:
                if getattr(error, "winerror", None) not in (5, 32, 33) or attempt == 11:
                    raise
                time.sleep(min(.05 * 2 ** attempt, 1.))
    finally:
        try:
            temporary.unlink(missing_ok=True)
        except OSError:
            pass  # Cleanup must not hide the original write/replace error.

def connect(path):
    db = sqlite3.connect(path)
    db.row_factory = sqlite3.Row
    return db

def audit(config):
    out = Path(config["output_dir"]); out.mkdir(parents=True, exist_ok=True)
    sources = sorted(Path(config["data_dir"]).glob("train_*.csv"))
    if not sources:
        raise FileNotFoundError("No train_*.csv: sample-only smoke requires explicit data_dir")
    fingerprint = [{"path": str(p), "size":p.stat().st_size, "mtime_ns":p.stat().st_mtime_ns} for p in sources]
    dbpath = out/"data.sqlite"
    if (out/"audit.json").exists():
        old = json.loads((out/"audit.json").read_text(encoding="utf-8"))
        if old["sources"] == fingerprint and dbpath.exists():
            return old
        raise RuntimeError("Data changed: use a new output_dir to preserve audit provenance")
    if dbpath.exists():
        raise RuntimeError("Incomplete audit DB: use a new output_dir or explicitly remove incomplete DB")
    db = connect(dbpath)
    db.executescript("""
      PRAGMA journal_mode=WAL;
      CREATE TABLE games(uid TEXT PRIMARY KEY, source TEXT, player_id TEXT, game_id TEXT,
        rank TEXT, color TEXT, sgf TEXT, sequence_hash TEXT, sgf_hash TEXT,
        n_moves INTEGER, size INTEGER, pass_count INTEGER, rules TEXT, komi REAL,
        parse_error TEXT, split TEXT, excluded TEXT);
      CREATE TABLE players(player_id TEXT PRIMARY KEY, rank TEXT, games INTEGER, split TEXT, conflict INTEGER);
    """)
    start = time.perf_counter(); count=0; errors=[]; headers={}
    for path in sources:
        batch=[]
        with path.open(encoding="utf-8-sig", newline="") as f:
            reader=csv.DictReader(f); headers[path.name]=reader.fieldnames
            required={"player_id","game_id","rank","color","sgf_content"}
            if not required.issubset(reader.fieldnames or []):
                raise ValueError(f"Missing columns in {path}: {reader.fieldnames}")
            for rownum,row in enumerate(reader,1):
                uid=f"{path.name}:{rownum}"; error=None; game=None
                try:
                    if row["rank"] not in RANKS or row["color"] not in ("B","W") or not row["player_id"]:
                        raise ValueError("invalid label/color/player")
                    game=parse_sgf(row["sgf_content"])
                except Exception as e:
                    error=f"{type(e).__name__}: {e}"
                    if len(errors)<100: errors.append({"uid":uid,"error":error})
                batch.append((uid,path.name,row["player_id"],row["game_id"],row["rank"],row["color"],row["sgf_content"],
                    game.identity() if game else None,hashlib.sha256(row["sgf_content"].encode()).hexdigest(),
                    len(game.moves) if game else 0,game.size if game else None,
                    sum(m=="pass" for _,m in game.moves) if game else 0,
                    game.rules if game else None,game.komi if game else None,error,None,error))
                if len(batch)>=2000:
                    db.executemany("INSERT INTO games VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",batch); batch=[]
                count+=1
            if batch: db.executemany("INSERT INTO games VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",batch)
        db.commit(); print(f"audit {path.name}: {count:,} rows, {time.perf_counter()-start:.1f}s",flush=True)
    db.executescript("""
      CREATE INDEX idx_player ON games(player_id);
      CREATE INDEX idx_seq ON games(sequence_hash);
      CREATE INDEX idx_gid ON games(source,game_id);
      INSERT INTO players SELECT player_id,MIN(rank),COUNT(*),NULL,COUNT(DISTINCT rank)>1 FROM games GROUP BY player_id;
      UPDATE games SET excluded='conflicting_player_labels' WHERE player_id IN (SELECT player_id FROM players WHERE conflict=1);
    """)
    def rows(sql): return [dict(r) for r in db.execute(sql)]
    report={"sources":fingerprint,"headers":headers,"total_rows":count,
        "rank_rows":rows("SELECT rank,COUNT(*) n,COUNT(DISTINCT player_id) players FROM games GROUP BY rank"),
        "color_counts":rows("SELECT rank,color,COUNT(*) n FROM games GROUP BY rank,color"),
        "conflicting_players":rows("SELECT * FROM players WHERE conflict=1"),
        "player_game_count_distribution":rows("SELECT rank,games,COUNT(*) players FROM players GROUP BY rank,games"),
        "duplicate_sequences":rows("SELECT COUNT(*) groups,COALESCE(SUM(n-1),0) extra_rows FROM (SELECT COUNT(*) n FROM games WHERE sequence_hash IS NOT NULL GROUP BY sequence_hash HAVING COUNT(*)>1)"),
        "duplicate_sgf":rows("SELECT COUNT(*) groups,COALESCE(SUM(n-1),0) extra_rows FROM (SELECT COUNT(*) n FROM games GROUP BY sgf_hash HAVING COUNT(*)>1)"),
        "raw_game_id_collisions":rows("SELECT COUNT(*) ids FROM (SELECT game_id FROM games GROUP BY game_id HAVING COUNT(DISTINCT source)>1)"),
        "board_sizes":rows("SELECT size,COUNT(*) n FROM games GROUP BY size"),
        "passes":rows("SELECT SUM(pass_count) pass_moves,SUM(pass_count>0) games_with_pass FROM games"),
        "metadata":rows("SELECT SUM(rules IS NULL) missing_rules,SUM(komi IS NULL) missing_komi FROM games"),
        "parse_errors":db.execute("SELECT COUNT(*) FROM games WHERE parse_error IS NOT NULL").fetchone()[0],
        "parse_error_examples":errors,"elapsed_seconds":time.perf_counter()-start,
        "legality_scope":"All rows parsed and coordinates checked; full legal replay on smoke/pilot selected games. Not an exhaustive legality audit of one million games.",
        "game_id_scope":"Raw game_id restarts in each rank file; identity is source+game_id AND canonical complete played sequence."}
    save(out/"audit.json",report); db.commit(); db.close(); return report

def split_data(config):
    out=Path(config["output_dir"]); db=connect(out/"data.sqlite")
    if (out/"splits.json").exists():
        return json.loads((out/"splits.json").read_text(encoding="utf-8"))
    rng=random.Random(config["seed"])
    for rank in RANKS:
        ids=[r[0] for r in db.execute("SELECT player_id FROM players WHERE rank=? AND conflict=0 ORDER BY player_id",(rank,))]
        rng.shuffle(ids); n=len(ids); a=int(n*.6); b=int(n*.8)
        if n>=5: a=max(1,min(a,n-2)); b=max(a+1,min(b,n-1))
        for name, group in (("train",ids[:a]),("validation",ids[a:b]),("test",ids[b:])):
            db.executemany("UPDATE players SET split=? WHERE player_id=?",[(name,p) for p in group])
    db.execute("UPDATE games SET split=(SELECT split FROM players WHERE players.player_id=games.player_id)")
    # Every observation of a leaking game is removed, not assigned by its label.
    db.executescript("""
      CREATE TABLE cross_sequences AS SELECT sequence_hash FROM games WHERE excluded IS NULL
        GROUP BY sequence_hash HAVING COUNT(DISTINCT split)>1;
      CREATE TABLE cross_ids AS SELECT source,game_id FROM games WHERE excluded IS NULL
        GROUP BY source,game_id HAVING COUNT(DISTINCT split)>1;
      UPDATE games SET excluded='cross_split_sequence' WHERE sequence_hash IN (SELECT sequence_hash FROM cross_sequences) AND excluded IS NULL;
      UPDATE games SET excluded='cross_split_source_game_id' WHERE EXISTS
        (SELECT 1 FROM cross_ids c WHERE games.source=c.source AND games.game_id=c.game_id) AND excluded IS NULL;
      UPDATE games SET excluded='duplicate_player_sequence' WHERE excluded IS NULL AND rowid NOT IN
        (SELECT MIN(rowid) FROM games WHERE excluded IS NULL GROUP BY player_id,sequence_hash);
      CREATE INDEX IF NOT EXISTS idx_sampling ON games(rank,split,excluded,color,uid,player_id);
    """)
    report={"seed":config["seed"],"ratios":[.6,.2,.2],
        "players":[dict(r) for r in db.execute("SELECT rank,split,COUNT(*) n FROM players WHERE conflict=0 GROUP BY rank,split")],
        "remaining":[dict(r) for r in db.execute("SELECT rank,split,COUNT(*) games,COUNT(DISTINCT player_id) players FROM games WHERE excluded IS NULL GROUP BY rank,split")],
        "excluded":[dict(r) for r in db.execute("SELECT excluded,COUNT(*) n FROM games WHERE excluded IS NOT NULL GROUP BY excluded")],
        "cross_sequence_groups":db.execute("SELECT COUNT(*) FROM cross_sequences").fetchone()[0],
        "cross_id_groups":db.execute("SELECT COUNT(*) FROM cross_ids").fetchone()[0]}
    db.commit(); save(out/"splits.json",report); db.close(); return report

def select_games(config, players_cap=None, games_cap=None):
    db=connect(Path(config["output_dir"])/"data.sqlite"); rng=random.Random(config["seed"])
    cap=players_cap or config["max_players_per_class"]; gc=games_cap or config["max_games_per_player"]
    selected=[]
    # Keep the same players when reducing games; independently stratified caps.
    limits={"train":int(cap*.6),"validation":int(cap*.2),"test":cap-int(cap*.6)-int(cap*.2)}
    for rank in RANKS:
        for split in ("train","validation","test"):
            ids=[r[0] for r in db.execute("SELECT DISTINCT player_id FROM games WHERE rank=? AND split=? AND excluded IS NULL ORDER BY player_id",(rank,split))]
            rng.shuffle(ids)
            for pid in ids[:limits[split]]:
                games=[dict(r) for r in db.execute("SELECT * FROM games WHERE player_id=? AND excluded IS NULL ORDER BY uid",(pid,))]
                # Separate RNG makes game selection invariant to other players' game counts.
                random.Random(f"{config['seed']}:{pid}").shuffle(games)
                selected.extend(games[:gc])
    db.close()
    # Round-robin ranks and a 3:1:1 split schedule, then add second/third games.
    # This also leaves a balanced partial artifact if interrupted.
    pools={}
    for row in selected:
        pools.setdefault((row["rank"],row["split"]),{}).setdefault(row["player_id"],[]).append(row)
    ordered=[]; used=set()
    for game_index in range(gc):
        counters={"train":0,"validation":0,"test":0}
        for slot in range(cap):
            split=("train","train","train","validation","test")[slot%5]
            player_index=counters[split]; counters[split]+=1
            for rank in RANKS:
                players=list(pools.get((rank,split),{}).values())
                if player_index<len(players) and game_index<len(players[player_index]):
                    row=players[player_index][game_index]
                    ordered.append(row);used.add(row["uid"])
    ordered.extend(row for row in selected if row["uid"] not in used)
    return ordered

def smoke_selection(config):
    db=connect(Path(config["output_dir"])/"data.sqlite"); result=[]
    # Equal ranks, both colors if available, from train ONLY (no validation/test tuning).
    for rank in RANKS:
        for color in ("B","W"):
            row=db.execute("SELECT * FROM games WHERE rank=? AND color=? AND split='train' AND excluded IS NULL ORDER BY uid LIMIT 1",(rank,color)).fetchone()
            if row: result.append(dict(row))
    db.close(); return result[:config["smoke_games"]]
