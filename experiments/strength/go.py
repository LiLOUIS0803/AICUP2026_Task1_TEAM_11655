"""Strict linear-SGF fast path plus sgfmill for general SGF; full legal replay."""
import hashlib
import json
import re
from dataclasses import dataclass

COLS = "ABCDEFGHJKLMNOPQRST"
SIMPLE = re.compile(r"\(;SZ\[(\d+)\]((?:;[BW]\[(?:[a-z]{2})?\])*)\)\Z")
MOVES = re.compile(r";([BW])\[([a-z]*)\]")

def coord(s, size=19):
    if s == "" or (s == "tt" and size <= 19):
        return "pass"
    if len(s) != 2 or not (0 <= ord(s[0])-97 < size and 0 <= ord(s[1])-97 < size):
        raise ValueError(f"out-of-board SGF coordinate: {s}")
    return COLS[ord(s[0])-97] + str(size-(ord(s[1])-97))

@dataclass
class Game:
    size: int
    moves: list
    initial: list
    rules: str | None = None
    komi: float | None = None
    initial_player: str = "B"

    def identity(self):
        # Rules/komi omitted deliberately: same played game must not cross splits.
        payload = [self.size, sorted(self.initial), self.initial_player, self.moves]
        return hashlib.sha256(json.dumps(payload, separators=(",", ":")).encode()).hexdigest()

def parse_sgf(text):
    match = SIMPLE.fullmatch(text.strip())
    if match:
        size = int(match[1])
        if not 2 <= size <= 19:
            raise ValueError(f"unsupported board size: {size}")
        return Game(size, [[c, coord(p, size)] for c,p in MOVES.findall(match[2])], [])
    from sgfmill import sgf
    sg = sgf.Sgf_game.from_bytes(text.encode("utf-8"))
    size = sg.get_size()
    if not 2 <= size <= 19:
        raise ValueError(f"unsupported board size: {size}")
    root = sg.get_root()
    initial = []
    ab, aw, ae = root.get_setup_stones()
    if ae:
        raise ValueError("root AE setup not supported")
    for color, stones in (("B", ab), ("W", aw)):
        initial += [[color, COLS[c]+str(r+1)] for r,c in sorted(stones)]
    moves = []
    for node in sg.get_main_sequence():
        if node is not root and any(node.has_property(p) for p in ("AB","AW","AE")):
            raise ValueError("midgame setup stones not supported")
        color, point = node.get_move()
        if color:
            moves.append([color.upper(), "pass" if point is None else COLS[point[1]]+str(point[0]+1)])
    pl = root.get("PL").upper() if root.has_property("PL") else ("W" if ab else "B")
    return Game(size, moves, initial,
                root.get("RU") if root.has_property("RU") else None,
                float(root.get("KM")) if root.has_property("KM") else None, pl)

def point(gtp, size):
    if gtp.lower() == "pass":
        return None
    return int(gtp[1:])-1, COLS.index(gtp[0])

def uses_positional_superko(rules):
    # KataGo v1.18.2 rules.cpp: Chinese uses SIMPLE; OGS/KGS use POSITIONAL.
    normalized=re.sub(r'[^a-z]','',str(rules).lower())
    return normalized in ('chineseogs','chinesekgs','tromptaylor','tromptaylorish')

def replay(game, rules="chinese"):
    """Reject occupied, suicide, out-of-range, immediate ko, non-alternation.

    Chinese is simple ko. Chinese-OGS/KGS positional superko is checked locally.
    Legal moves after double pass are replayed as recorded, never fabricated.
    """
    from sgfmill import boards
    board = boards.Board(game.size)
    black = [point(p, game.size) for c,p in game.initial if c == "B"]
    white = [point(p, game.size) for c,p in game.initial if c == "W"]
    if not board.apply_setup(black, white, []):
        raise ValueError("invalid setup")
    ko = None
    expected = game.initial_player
    positional = uses_positional_superko(rules)
    def board_key():
        return frozenset(board.list_occupied_points())
    seen={board_key()} if positional else set()
    for index,(color, move) in enumerate(game.moves):
        if color != expected:
            raise ValueError(f"non-alternating move {index+1}")
        p = point(move, game.size)
        if p is None:
            ko = None
        else:
            r,c = p
            if not (0 <= r < game.size and 0 <= c < game.size):
                raise ValueError(f"out of board at {index+1}")
            if board.get(r,c) is not None or p == ko:
                raise ValueError(f"occupied/ko at {index+1}")
            ko = board.play(r,c,color.lower())
            if board.get(r,c) != color.lower():
                raise ValueError(f"suicide at {index+1}")
            if positional:
                state=board_key()
                if state in seen: raise ValueError(f"positional superko at {index+1}")
                seen.add(state)
        expected = "W" if color == "B" else "B"
    return True

def blocks(game, color, length=10):
    own = [i for i,(c,_) in enumerate(game.moves) if c == color]
    # Disjoint chronological thirds. Never bridge thirds for rolling/run features.
    result = []
    for b,stage in enumerate(("early", "middle", "late")):
        lo, hi = len(own)*b//3, len(own)*(b+1)//3
        n = min(length, hi-lo)
        start = lo + max(0, (hi-lo-n)//2)
        result += [{"turn": own[j], "own_index": j, "block_id": b, "stage": stage,
                    "block_length": n, "target_total_moves":len(own)}
                   for j in range(start, start+n)]
    return result

def perspective(info, color):
    # Engine config is explicitly BLACK; values are mover-relative even after move.
    return (float(info["scoreLead"]), float(info["winrate"])) if color == "B" else (
        -float(info["scoreLead"]), 1-float(info["winrate"]))

def losses(best, actual, color):
    bs,bw = perspective(best, color)
    acs,acw = perspective(actual, color)
    return {"best_score":bs,"actual_score":acs,"best_winrate":bw,"actual_winrate":acw,
            "score_loss":bs-acs,"winrate_loss":bw-acw,
            "score_loss_clipped":max(0.,bs-acs),"winrate_loss_clipped":max(0.,bw-acw)}
