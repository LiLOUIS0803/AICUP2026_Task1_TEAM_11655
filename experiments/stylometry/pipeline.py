import hashlib
import json
import math
from pathlib import Path
import random
import time

import numpy as np
import torch
from torch.nn import functional as F

from .data import (load_config, make_batch, read_game, sample_training_batch,
                   save_json, take_window, validate_manifest)
from .model import GameEncoder, GE2ELoss


def fingerprint(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024*1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def device_for(name):
    if name == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable; explicitly set training.device=cpu to use CPU")
    return torch.device(name)


@torch.inference_mode()
def encode_game(model, record, config, device):
    model.eval()
    game = read_game(record)
    end = max(0, len(game["turns"])-config["window"])
    starts = sorted(set(np.linspace(0, end, config["inference_windows"]).round().astype(int).tolist()))
    batch = make_batch([take_window(game, start, config["window"]) for start in starts], device)
    return F.normalize(model(*batch).mean(0), dim=0, eps=1e-8).cpu().numpy()


def center(vectors):
    value = np.asarray(vectors, dtype=np.float64).mean(0)
    norm = np.linalg.norm(value)
    if norm < 1e-8:
        raise ValueError("Degenerate player center")
    return value/norm


def rank_candidates(query, centers):
    # Explicit lexical tie-break; IDs are strings, never indices presented as IDs.
    return sorted(((player, float(np.dot(query, vector))) for player, vector in centers.items()),
                  key=lambda item: (-item[1], item[0]))


def ranking_score(target, ranked):
    ids = [p for p, _ in ranked]
    position = ids.index(target)+1
    return {"rank": position, "score": math.exp(-(position-1)) if position <= 5 else 0.0,
            "top1": int(position == 1), "top5": int(position <= 5)}


def evaluate_players(model, players, config, device):
    if len(players) < 5:
        raise ValueError("Evaluation requires at least five candidates")
    reference = config["reference_games"]
    needed = reference+max(config["query_games"])
    centers, queries = {}, {}
    for player in players:
        if len(player["games"]) < needed:
            raise ValueError("Not enough disjoint reference/query games")
        vectors = [encode_game(model, game, config, device) for game in player["games"][:needed]]
        pid = player["player_id"]
        centers[pid] = center(vectors[:reference])
        queries[pid] = vectors[reference:]
    rows, summary = [], {}
    for count in config["query_games"]:
        group = []
        for pid, vectors in queries.items():
            ranked = rank_candidates(center(vectors[:count]), centers)
            item = {"player_id": pid, "num_games": count, **ranking_score(pid, ranked),
                    "top5_ids": [p for p, _ in ranked[:5]]}
            group.append(item); rows.append(item)
        summary[str(count)] = {key: sum(r[key] for r in group)/len(group)
                               for key in ("score", "top1", "top5")}
        summary[str(count)]["questions"] = len(group)
    return {"candidate_players": len(players), "reference_games": reference,
            "scope": "held-out-player proxy; not official competition performance",
            "uniform_random_baseline": {
                "score": sum(math.exp(-i) for i in range(5))/len(players),
                "top1": 1/len(players), "top5": 5/len(players)},
            "by_query_games": summary,
            "mean_score": float(np.mean([r["score"] for r in rows])), "predictions": rows}


def atomic_checkpoint(path, state):
    path = Path(path)
    temporary = path.with_suffix(".tmp")
    torch.save(state, temporary)
    temporary.replace(path)


def load_encoder(checkpoint_path, device):
    state = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    model = GameEncoder(**state["config"]["model"]).to(device)
    model.load_state_dict(state["model"])
    model.eval()
    return model, state


def train(config, resume=False):
    out = Path(config["output_dir"])
    manifest = load_config(out/"manifest.json")
    validate_manifest(manifest)
    # Hyperparameters may be tuned, but prepared data/sampling settings may not silently change.
    data_keys = ("seed", "fallback_rules", "train_players", "validation_players", "test_players",
                 "train_games", "reference_games", "query_games")
    if any(config[k] != manifest["config"][k] for k in data_keys):
        raise ValueError("Prepared dataset differs from configuration; prepare a new output_dir")
    options = config["training"]
    p, m = options["players_per_batch"], options["games_per_player"]
    players = manifest["splits"]["train"]
    if p < 2 or m < 2 or p > len(players) or any(len(r["games"]) < m for r in players):
        raise ValueError("Insufficient distinct players/games for GE2E batch")
    torch.set_num_threads(options.get("threads", 4))
    torch.manual_seed(config["seed"])
    rng = random.Random(config["seed"])
    device = device_for(options["device"])
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    model, objective = GameEncoder(**config["model"]).to(device), GE2ELoss().to(device)
    optimizer = torch.optim.AdamW(list(model.parameters())+list(objective.parameters()),
                                  lr=options["learning_rate"], weight_decay=options["weight_decay"])
    signature = fingerprint(out/"manifest.json")
    start_step, best_score, history = 0, -1.0, []
    latest = out/"last.pt"
    if latest.exists():
        if not resume:
            raise FileExistsError("Training checkpoint exists; pass --resume or choose a new output_dir")
        state = torch.load(latest, map_location="cpu", weights_only=True)
        if state["manifest_sha256"] != signature or state["config"] != config:
            raise ValueError("Checkpoint/data/config mismatch")
        model.load_state_dict(state["model"])
        objective.load_state_dict(state["objective"])
        optimizer.load_state_dict(state["optimizer"])
        rng.setstate(state["python_rng"])
        torch.set_rng_state(state["torch_rng"])
        if device.type == "cuda" and state.get("cuda_rng") is not None:
            torch.cuda.set_rng_state_all(state["cuda_rng"])
        start_step, best_score, history = state["step"], state["best_score"], state["history"]
    elif resume:
        raise FileNotFoundError("No checkpoint to resume")
    started = time.perf_counter()
    for step in range(start_step+1, options["steps"]+1):
        model.train()
        batch = sample_training_batch(players, p, m, config["window"], rng, device)
        optimizer.zero_grad(set_to_none=True)
        embeddings = model(*batch).reshape(p, m, -1)
        loss = objective(embeddings)
        if not torch.isfinite(loss):
            raise FloatingPointError("Non-finite training loss")
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(list(model.parameters())+list(objective.parameters()), 5.0)
        if not torch.isfinite(norm):
            raise FloatingPointError("Non-finite gradient norm")
        optimizer.step()
        item = {"step": step, "loss": float(loss.detach()), "gradient_norm": float(norm)}
        history.append(item)
        print(f"train step={step} loss={item['loss']:.5f}", flush=True)
        if step % options["validate_every"] == 0 or step == options["steps"]:
            # Test players are never embedded or scored during training.
            evaluation = evaluate_players(model, manifest["splits"]["validation"], config, device)
            evaluation["checkpoint_step"] = step
            item["validation_score"] = evaluation["mean_score"]
            improved = evaluation["mean_score"] > best_score
            best_score = max(best_score, evaluation["mean_score"])
            state = {"config": config, "step": step, "model": model.state_dict(),
                     "objective": objective.state_dict(), "optimizer": optimizer.state_dict(),
                     "manifest_sha256": signature, "best_score": best_score, "history": history,
                     "python_rng": rng.getstate(), "torch_rng": torch.get_rng_state(),
                     "cuda_rng": torch.cuda.get_rng_state_all() if device.type == "cuda" else None}
            atomic_checkpoint(latest, state)
            if improved:
                atomic_checkpoint(out/"best.pt", state)
                save_json(out/"validation.json", evaluation)
            save_json(out/"training.json", {"history": history, "best_score": best_score,
                "elapsed_this_run_seconds": time.perf_counter()-started,
                "parameters": sum(t.numel() for t in model.parameters()),
                "device": str(device), "peak_allocated_gpu_bytes":
                torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None})
            print(f"validation score={evaluation['mean_score']:.5f} best={best_score:.5f}", flush=True)
    return out/"best.pt"


def evaluate_checkpoint(config, split="test"):
    if split not in ("validation", "test"):
        raise ValueError("Only held-out splits may be evaluated")
    out = Path(config["output_dir"])
    manifest = load_config(out/"manifest.json")
    validate_manifest(manifest)
    device = device_for(config["training"]["device"])
    torch.set_num_threads(config["training"].get("threads", 4))
    model, state = load_encoder(out/"best.pt", device)
    if state["manifest_sha256"] != fingerprint(out/"manifest.json") or state["config"] != config:
        raise ValueError("Checkpoint/data/config mismatch")
    result = evaluate_players(model, manifest["splits"][split], config, device)
    result.update({"split": split, "checkpoint_step": state["step"],
                   "checkpoint_sha256": fingerprint(out/"best.pt")})
    save_json(out/f"{split}.json", result)
    write_report(out)
    return result


def write_report(out):
    out = Path(out)
    training = load_config(out/"training.json")
    text = ["# Task 1：Stylometry 小型實驗", "",
            "這是直接從 SGF 學習的 CNN＋Transformer＋GE2E 圍棋版本，未加入 KataGo 特徵。",
            "本次只驗證流程可訓練與評估；少量更新不代表模型已收斂。", "",
            f"模型參數：{training['parameters']:,}；裝置：{training['device']}。", "",
            "| 集合 | 候選人數 | 每人 reference | 查詢盤數 | 題數 | 指數衰減分 | Top-1 | Top-5 |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for split in ("validation", "test"):
        path = out/f"{split}.json"
        if not path.exists():
            continue
        result = load_config(path)
        for count, values in result["by_query_games"].items():
            text.append(f"| {split} | {result['candidate_players']} | {result['reference_games']} | "
                        f"{count} | {values['questions']} | {values['score']:.4f} | "
                        f"{values['top1']:.4f} | {values['top5']:.4f} |")
    text += ["", "玩家在 train／validation／test 間互斥，reference 與 query 棋局亦互斥。",
             "這是小候選池代理評估，不是官方 400 人、每人 100 盤 reference 的比賽分數。",
             "模型選擇僅使用 validation；test 由獨立 evaluate 命令執行。", ""]
    validation = load_config(out/"validation.json")
    baseline = validation.get("uniform_random_baseline")
    if baseline:
        text += [f"此候選池的均勻隨機基準：指數衰減分 {baseline['score']:.4f}、"
                 f"Top-1 {baseline['top1']:.4f}、Top-5 {baseline['top5']:.4f}。", ""]
    (out/"REPORT.md").write_text("\n".join(text), encoding="utf-8")
