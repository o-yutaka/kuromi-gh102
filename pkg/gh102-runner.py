#!/usr/bin/env python3
"""GH102 shard runner — payloads f2 (round 102) and arm2 (round 103).

f2:   pkg/f2-jobs.txt holds `=== name` blocks of solver job text
      (real0000..real1273, then null0000..null1273). A block's global
      index is its order in the file.
arm2: pkg/arm2-jobs.txt.gz holds compact lines
      (idx variant base L primer j delta v); the semantics-(ii)
      stream is reconstructed (pure stream, digit at j-1 set to v)
      and the SHA-256 over ALL reconstructed streams is asserted
      against pkg/checks.json BEFORE any job runs. Null job texts
      follow in pkg/arm2-null-jobs.txt (global indices 121321+k).
Selection: global index % nshards == shard. Resumable: names already
present in out/results.jsonl are skipped. Output rows:
{"name": ..., "result": "RESULT ..."} (raw solver line, unparsed).
"""
import argparse
import gzip
import hashlib
import json
import os
import subprocess
import tempfile
import threading
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
SOLVER = os.path.join(HERE, "solverx")
LM = os.path.join(HERE, "round55-lm.bin")
CT = ("OBKRUOXOGHULBSOLIFBBWFLRVQQPRNGKSSOTWTQSJQSSEKZZWATJKL"
      "UDIAWINFBNYPVTTMZFPKWGDKZXTJCDIGKUHUAUEKCAR")
CRIB_POS = list(range(21, 34)) + list(range(63, 74))
CRIB_PT = "EASTNORTHEASTBERLINCLOCK"


def gen_full_stream(digs, variant, base, n=97):
    L = len(digs)
    d = list(digs)
    while len(d) < n:
        i = len(d)
        d.append((d[i - L] + d[i - L + 1]) % base if variant == "V1"
                 else (d[i - L] + d[i - 1]) % base)
    return d[:n]


def blocks(path):
    out, name, buf = [], None, []
    for line in open(path):
        if line.startswith("=== "):
            if name is not None:
                out.append((name, "".join(buf)))
            name, buf = line[4:].strip(), []
        else:
            buf.append(line)
    if name is not None:
        out.append((name, "".join(buf)))
    return out


def load_jobs(payload):
    jobs = []          # (name, job_text)
    if payload == "f2":
        jobs = blocks(os.path.join(HERE, "f2-jobs.txt"))
        assert len(jobs) == 2548, len(jobs)
    elif payload == "arm2":
        raw = gzip.open(os.path.join(HERE, "arm2-jobs.txt.gz"),
                        "rt").read().splitlines()
        assert len(raw) == 121321, len(raw)
        h = hashlib.sha256()
        recs = []
        for line in raw:
            f = line.split()
            idx, variant, base, L, primer, j, delta, v = (
                int(f[0]), f[1], int(f[2]), int(f[3]), f[4],
                int(f[5]), int(f[6]), int(f[7]))
            s = gen_full_stream([int(c) for c in primer], variant, base)
            s[j - 1] = v
            digits = "".join(map(str, s))
            h.update(digits.encode())
            recs.append((idx, variant, base, primer, digits))
        want = json.load(open(os.path.join(HERE, "checks.json")))
        got = h.hexdigest()
        assert got == want["streams_sha256"], \
            f"STREAM HASH MISMATCH {got} != {want['streams_sha256']}"
        print("arm2 stream reconstruction hash VERIFIED", flush=True)
        for idx, variant, base, primer, digits in recs:
            jt = "\n".join([
                f"CT={CT}",
                "CRIBPOS=" + ",".join(str(p) for p in CRIB_POS),
                f"CRIBPT={CRIB_PT}", f"VARIANT={variant}",
                f"BASE={base}", f"PRIMER={primer}", f"DIGITS={digits}",
                "BEAM1=8000", "BEAM2=4000", "MU=-6.0", "MU3=-3.9",
                "TRIW=0.7", "POLISH=1"]) + "\n"
            jobs.append((f"arm2-{idx:06d}", jt))
        jobs += blocks(os.path.join(HERE, "arm2-null-jobs.txt"))
        assert len(jobs) == 121321 + 320, len(jobs)
    else:
        raise SystemExit(f"unknown payload {payload}")
    return jobs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--payload", required=True)
    ap.add_argument("--shard", type=int, required=True)
    ap.add_argument("--nshards", type=int, default=20)
    ap.add_argument("--out", default="out")
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    resfile = os.path.join(a.out, "results.jsonl")
    done = set()
    if os.path.exists(resfile):
        for line in open(resfile):
            done.add(json.loads(line)["name"])
    jobs = [(i, n, t) for i, (n, t) in enumerate(load_jobs(a.payload))
            if i % a.nshards == a.shard and n not in done]
    print(f"shard {a.shard}/{a.nshards}: {len(jobs)} jobs to run",
          flush=True)
    lock = threading.Lock()
    fout = open(resfile, "a")

    def one(job):
        i, name, text = job
        with tempfile.NamedTemporaryFile("w", suffix=".job",
                                         delete=False) as f:
            f.write(text)
            path = f.name
        try:
            cp = subprocess.run([SOLVER, path, LM], capture_output=True,
                                text=True, timeout=1200)
            line = cp.stdout.strip()
            if not line.startswith("RESULT"):
                line = f"RESULT ERROR rc={cp.returncode} " + \
                    (cp.stdout + cp.stderr).strip()[:200]
        except subprocess.TimeoutExpired:
            line = "RESULT ERROR timeout"
        finally:
            os.unlink(path)
        with lock:
            fout.write(json.dumps({"name": name, "result": line}) + "\n")
            fout.flush()
        return 1

    n = 0
    with ThreadPoolExecutor(max_workers=a.workers) as ex:
        for _ in ex.map(one, jobs):
            n += 1
            if n % 200 == 0:
                print(f"  {n}/{len(jobs)}", flush=True)
    fout.close()
    print(f"shard {a.shard}: DONE {n} jobs", flush=True)


if __name__ == "__main__":
    main()
