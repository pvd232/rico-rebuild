"""Generate deterministic work orders and outcome-free splits. Python 3.11+."""
from pathlib import Path
import hashlib, json, sys

HERE = Path(__file__).resolve().parent
from frozen_design import RAW
P = json.loads(RAW)
PROTOCOL = hashlib.sha256(RAW).hexdigest()

def digest(b):
    return hashlib.sha256(b).hexdigest()

def schedule(n, seed, steps=180, batch=128, hidden=341):
    """Cycle a fixed random ordering so every gene anchors 13 or 14 times."""
    if not 0 < batch <= hidden < n-16:
        raise ValueError("insufficient eligible donors")
    order = sorted(range(n), key=lambda i: digest(f"anchor/{seed}/{i}".encode()))
    for j in range(steps):
        rows = [order[(j*batch+k) % n] for k in range(batch)]
        anchors = set(rows)
        others = sorted(set(range(n))-anchors,
                        key=lambda i: digest(f"hidden/{seed}/{j}/{i}".encode()))
        yield rows, sorted(anchors.union(others[:hidden-batch]))

def fresh(ids):
    salt = P["decisions"]["fresh_salt"]
    if len(set(ids)) != P["fit"] or len(ids) != P["fit"] or any(not i or i.strip()!=i for i in ids):
        raise ValueError("expected 1703 distinct canonical FIT perturbation IDs")
    order = sorted(ids, key=lambda i: digest((salt+"/"+i).encode()))
    k = P["decisions"]["fresh_n"]
    return {"validation":order[:k], "discovery":order[k:]}

def jobs():
    order = ["R","W180","G180","G","M","Q","J","D"]
    for arm in order:
        for group in ("both","direct"):
            for seed in P["seeds"]:
                key = f"{group}_{seed}"
                yield dict(id=key+"_"+arm, key=key, seed=seed, arm=arm,
                           static=P["static"][group], **P["arms"][arm],
                           **P["checkpoints"][key])

if __name__=="__main__":
    if len(sys.argv)==2:
        print(json.dumps(fresh(Path(sys.argv[1]).read_text().splitlines()),indent=2))
    else:
        print(json.dumps(dict(protocol_sha256=digest((HERE/"protocol.json").read_bytes()),
                              jobs=list(jobs())),indent=2))
