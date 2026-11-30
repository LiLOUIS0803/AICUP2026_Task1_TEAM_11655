import hashlib
import json
import os
from pathlib import Path
import queue
import re
import sqlite3
import subprocess
import threading
import time
from .data import save
from .go import blocks, losses, parse_sgf, replay
from .timing import recorded_batch_seconds

def sha(path):
    h=hashlib.sha256()
    with open(path,"rb") as f:
        for part in iter(lambda:f.read(1024*1024),b""): h.update(part)
    return h.hexdigest()

class Engine:
    def __init__(self,config):
        self.config=config; self.process=None; self.messages=queue.Queue()
        installation=json.loads(Path(config["installation"]).read_text(encoding="utf-8-sig"))
        self.env=os.environ.copy()
        self.env["PATH"]=installation["runtimeLibraryDir"]+os.pathsep+self.env["PATH"]
        config_text=Path(config['analysis_config']).read_text()
        if not re.search(r'(?m)^\s*reportAnalysisWinratesAs\s*=\s*BLACK(?:\s|$)',config_text):
            raise ValueError('This pipeline requires reportAnalysisWinratesAs = BLACK for its explicit mover-view conversion')
        self.signature={"model_sha256":sha(config["model"]),"engine_sha256":sha(config["engine"]),
            "config_sha256":sha(config["analysis_config"]),
            "config_text":config_text,
            "engine_version":subprocess.check_output([config["engine"],"version"],env=self.env,text=True),
            "runtime":installation["runtimeNote"],"human_model":False}
        out=Path(config["output_dir"]); out.mkdir(parents=True,exist_ok=True)
        save(out/"engine_provenance.json", self.signature)
        self.db=sqlite3.connect(config["cache_db"])
        self.db.execute("CREATE TABLE IF NOT EXISTS cache(key TEXT PRIMARY KEY, request TEXT, response TEXT, elapsed REAL)")
        self.hits=0; self.calls=0; self.total_seconds=0
        self.start()

    def start(self):
        self.log=open(Path(self.config["output_dir"])/"engine.stderr.log","a",encoding="utf-8")
        self.process=subprocess.Popen([self.config["engine"],"analysis","-model",self.config["model"],
            "-config",self.config["analysis_config"]],stdin=subprocess.PIPE,stdout=subprocess.PIPE,
            stderr=self.log,text=True,encoding="utf-8",env=self.env,bufsize=1)
        messages=self.messages
        def reader(proc):
            try:
                for line in proc.stdout:
                    try: messages.put(json.loads(line))
                    except Exception: messages.put({"reader_error":line})
            finally: messages.put({"eof":True})
        threading.Thread(target=reader,args=(self.process,),daemon=True).start()

    def close(self):
        if self.process:
            try:
                self.process.stdin.close(); self.process.wait(timeout=10)
            except Exception:
                self.process.kill(); self.process.wait()
            self.process.stdout.close(); self.log.close(); self.process=None

    def key(self,query,context):
        return hashlib.sha256(json.dumps([self.signature,context,query],sort_keys=True,separators=(",",":")).encode()).hexdigest()

    def batch(self,queries,context):
        results=[None]*len(queries); pending={}; started=time.perf_counter()
        for i,q in enumerate(queries):
            key=self.key(q,context)
            hit=self.db.execute("SELECT response FROM cache WHERE key=?",(key,)).fetchone()
            if hit:
                results[i]=json.loads(hit[0]); self.hits+=1
            elif key in pending: pending[key]["indices"].append(i)
            else: pending[key]={"query":q,"indices":[i]}
        try:
            for key,item in pending.items():
                self.process.stdin.write(json.dumps({"id":key,**item["query"]})+"\n")
            self.process.stdin.flush()
        except (BrokenPipeError,OSError) as e:
            for item in pending.values():
                for i in item["indices"]: results[i]={"error":f"engine_write: {e}"}
            return results
        deadline=started+self.config["timeout_seconds"]
        while pending:
            try: response=self.messages.get(timeout=max(.01,deadline-time.perf_counter()))
            except queue.Empty:
                response={"fatal":"timeout"}
            if any(k in response for k in ("eof","reader_error","fatal")):
                for item in pending.values():
                    for i in item["indices"]: results[i]={"error":str(response)}
                self.close(); self.messages=queue.Queue(); self.start(); break
            key=response.get("id")
            if key not in pending or response.get("isDuringSearch",False): continue
            item=pending.pop(key); elapsed=time.perf_counter()-started
            if "error" not in response and "rootInfo" in response:
                response["request_seconds"]=elapsed
                self.db.execute("INSERT OR REPLACE INTO cache VALUES (?,?,?,?)",
                    (key,json.dumps(item["query"]),json.dumps(response),elapsed))
                self.calls+=1
            for i in item["indices"]: results[i]=response
        self.db.commit(); self.total_seconds+=time.perf_counter()-started
        return results

def request(game,moves,config,visits,komi=None):
    rules=game.rules if game.rules is not None else config["fallback_rules"]
    return {"moves":moves,"initialStones":game.initial,"initialPlayer":game.initial_player,
        "boardXSize":game.size,"boardYSize":game.size,"rules":rules,
        "komi":komi if komi is not None else (game.komi if game.komi is not None else config["fallback_komi"]),
        "maxVisits":visits,"analysisPVLen":1}

def extract(engine,row,visits,positions=None,komi=None):
    config=engine.config; game=parse_sgf(row["sgf"])
    positions=positions if positions is not None else blocks(game,row["color"],config["block_length"])
    base=[]
    for pos in positions:
        base.append({"uid":row["uid"],"player_id":row["player_id"],"game_id":row["game_id"],
            "rank":row["rank"],"split":row["split"],"color":row["color"],**pos,
            "move_number":pos["turn"]+1,"actual_move":game.moves[pos["turn"]][1],
            "recommended_move":None,"error":None,"visits":visits,"status":"pending",
            "rules":game.rules or config["fallback_rules"],
            "komi":komi if komi is not None else (game.komi if game.komi is not None else config["fallback_komi"]),
            "rules_assumed":game.rules is None,"komi_assumed":game.komi is None})
    try:
        if game.size!=19: raise ValueError(f"pilot only supports 19x19, got {game.size}")
        replay(game,game.rules or config["fallback_rules"])
    except Exception as e:
        for r in base: r.update(error=f"replay: {e}",status="error")
        return base
    context={"full_game_sequence":game.identity()}
    before=engine.batch([request(game,game.moves[:p["turn"]],config,visits,komi) for p in positions],context)
    branches=[]; mapping=[]
    for i,(record,res) in enumerate(zip(base,before)):
        if "error" in res or not res.get("moveInfos"):
            record.update(error=f"pre: {res.get('error','no legal recommendation')}",status="error"); continue
        rec=min(res["moveInfos"],key=lambda x:x.get("order",0))["move"]
        record["recommended_move"]=rec
        record["pre_root"]=res["rootInfo"]
        record["pre_request_seconds"]=res.get("request_seconds")
        prefix=game.moves[:record["turn"]]
        for role,move in (("best",rec),("actual",record["actual_move"])):
            # Identical query keys reuse the SAME response, enforcing exactly zero loss.
            branches.append(request(game,prefix+[[record["color"],move]],config,visits,komi))
            mapping.append((i,role))
    responses=engine.batch(branches,context) if branches else []
    for (i,role),res in zip(mapping,responses):
        if "error" in res or "rootInfo" not in res:
            base[i].update(error=f"{role}: {res.get('error','no rootInfo')}",status="error")
        else:
            base[i][role+"_root"]=res["rootInfo"]
            base[i][role+"_request_seconds"]=res.get("request_seconds")
    for record in base:
        if record["error"] is None and all(k in record for k in ("best_root","actual_root")):
            record.update(losses(record["best_root"],record["actual_root"],record["color"]),status="ok")
            record["same_move"]=record["recommended_move"]==record["actual_move"]
    return base

def analyze_games(engine,rows,tag,visits):
    out=Path(engine.config["output_dir"])/tag; out.mkdir(exist_ok=True)
    all_records=[]; start=time.perf_counter()
    sig=hashlib.sha256(json.dumps([engine.signature,visits,engine.config["block_length"],
        engine.config["fallback_rules"],engine.config["fallback_komi"]],sort_keys=True).encode()).hexdigest()
    for n,row in enumerate(rows,1):
        path=out/(hashlib.sha256(row["uid"].encode()).hexdigest()+".json")
        if path.exists():
            stored=json.loads(path.read_text(encoding="utf-8"))
            if stored["signature"]!=sig: raise RuntimeError("Extraction settings changed; use a new output_dir")
            records=stored["records"]
        else:
            records=extract(engine,row,visits)
            # Errors remain visible, and are retried on a resumed extraction.
            if all(r["status"]=="ok" for r in records): save(path,{"signature":sig,"records":records})
        all_records.extend(records)
        if n%5==0 or n==len(rows):
            print(f"{tag}: {n}/{len(rows)} games, {time.perf_counter()-start:.1f}s, cache={engine.hits}, calls={engine.calls}",flush=True)
    save(Path(engine.config["output_dir"])/(tag+".json"),all_records)
    return all_records,time.perf_counter()-start
