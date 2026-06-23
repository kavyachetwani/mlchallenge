"""Build kernels/ta-regen-train/script.py: Jivansh's run.py/src (copied into ./code, patched only with --save_s2)
embedded as a tarball, run with the ber-big-train flags (EXPERIMENTS row), plus a decoy-duplicated B pass, reusing his block/dense2 caches.

  python build.py && kaggle kernels push -p .
"""
import base64, io, os, tarfile

HERE = os.path.dirname(os.path.abspath(__file__))
ARGS = ("--stages train --reuse '/kaggle/input/**/work' --routes tok --stage2 --model xgb "
        "--frac_a 0.45 --frac_b 0.45 --cap_tok 20 --cap_dense 20 --cap_rdense 2 --s2_topk 15 --s2_minp 0.005 "
        "--neg_rate 0.25 --drop_s1 0.19 --global_sims --save_s2 --save_s2_dup --dup_near 5 --jobs 4")


def make_blob():
    """Tar+base64 the copied code folder (src, scripts, artifacts) without caches."""
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as t:
        t.add(os.path.join(HERE, "code"), arcname="code", filter=lambda x: None if "__pycache__" in x.name else x)
    return base64.b64encode(buf.getvalue()).decode()


TEMPLATE = r'''"""ta-regen-train: regenerate ber-big-train stage-2 features (his code, --save_s2/--save_s2_dup patch only)."""
import base64, io, os, subprocess, sys, tarfile, glob, json, time

W = "/kaggle/working"
LOG = f"{W}/ta-regen-train.log"


GUARD_S = 10.5 * 3600      # wall-clock guard: kill the pipeline and still run post() before Kaggle's 12h limit
T_START = time.time()


def sh(cmd):
    """Run a shell command, streaming its output to stdout and the log file; kill it at the wall-clock guard.
    Returns the exit code (-9 if killed by the guard)."""
    import threading
    with open(LOG, "a") as lf:
        p = subprocess.Popen(cmd, shell=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                             start_new_session=True)
        timer = threading.Timer(max(60, GUARD_S - (time.time() - T_START)),
                                lambda: (lf.write("WALL-CLOCK GUARD: killing pipeline\n"), os.killpg(p.pid, 9)))
        timer.start()
        for line in p.stdout:
            sys.stdout.write(line); sys.stdout.flush(); lf.write(line); lf.flush()
        rc = p.wait(); timer.cancel()
        return rc


def post(rc, t0):
    """Always-run epilogue: country-tagged val scores, s2feat summary, metrics.json, drop symlinks/code."""
    import polars as pl
    wk = f"{W}/work"
    m = {"pipeline_exit": rc, "runtime_s": round(time.time() - t0)}
    try:
        best = [l.strip() for l in open(LOG) if " BEST " in l]
        m["best_lines"] = best[-2:]
        vs = f"{wk}/val_scores.parquet"
        if os.path.exists(vs):
            c = pl.read_parquet(f"{wk}/train_s1n.parquet", columns=["entity_id", "country"]).rename({"entity_id": "s1"})
            v = pl.read_parquet(vs).join(c, on="s1", how="left")
            v.write_parquet(f"{wk}/val_scores_country.parquet")
            m["val_pairs"] = v.height; m["val_s1"] = v["s1"].n_unique()
            m["val_mean_p"] = float(v["p"].mean()); m["val_pos_rate"] = float(v["y"].mean())
        for tag in ["s2feat", "s2dup"]:
          parts = sorted(glob.glob(f"{wk}/{tag}_train/*.parquet"))
          if parts:
            s = pl.scan_parquet(parts)
            agg = s.group_by("country", "is_val").agg(pl.len().alias("pairs"), pl.col("s1").n_unique().alias("s1"),
                                                      pl.col("y").sum().alias("pos"), pl.col("hard").sum().alias("hard")).collect()
            m[f"{tag}_parts"] = len(parts)
            m[f"{tag}_summary"] = agg.sort("country", "is_val").to_dicts()
            m[f"{tag}_columns"] = s.collect_schema().names()
    except Exception as ex:
        m["post_error"] = repr(ex)
    for f in glob.glob(f"{wk}/*"):
        if os.path.islink(f):
            os.unlink(f)                      # reused inputs: do not re-export his caches
    subprocess.run(f"rm -rf {W}/code", shell=True)
    json.dump(m, open(f"{W}/metrics.json", "w"), indent=1, default=str)
    print(json.dumps(m, indent=1, default=str), flush=True)


def main():
    """Extract code, install deps, run his pipeline; never let the kernel fail (Kaggle drops failed outputs)."""
    t0 = time.time(); rc = -1
    try:
        os.makedirs(f"{W}/code", exist_ok=True)
        tarfile.open(fileobj=io.BytesIO(base64.b64decode(BLOB)), mode="r:gz").extractall(W)
        sh("pip install -q sparse_dot_topn indic_transliteration rapidfuzz polars lightgbm 2>&1 | tail -2")
        sh("nvidia-smi --query-gpu=name,memory.total --format=csv || true; ls -la /kaggle/input/*/*/* || true")
        data = glob.glob("/kaggle/input/**/dataset/train", recursive=True)[0].rsplit("/", 1)[0]
        rc = sh(f"cd {W}/code && python -u scripts/run.py --data {data} --work {W}/work ARGS")
    except Exception as ex:
        print("WRAPPER_ERROR", repr(ex), flush=True)
    finally:
        post(rc, t0)
        print("PIPELINE_EXIT=%d" % rc, flush=True)


BLOB = "BLOBDATA"
if __name__ == "__main__":
    main()
'''

if __name__ == "__main__":
    open(os.path.join(HERE, "script.py"), "w").write(TEMPLATE.replace("ARGS", ARGS).replace("BLOBDATA", make_blob()))
    print("script.py written")
