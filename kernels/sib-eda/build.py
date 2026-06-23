"""Build kernels/sib-eda/script.py: the wrapper below + eda.py + Jivansh's src/ber (read-only copy in ./code/src)
embedded as a base64 tarball.

  python build.py && kaggle kernels push -p .
"""
import base64, io, os, tarfile

HERE = os.path.dirname(os.path.abspath(__file__))
N_SAMPLE = 60_000

WRAPPER = r'''

# ============================================================================ Kaggle wrapper
import base64 as _b64, io as _io, json as _json, subprocess as _sp, sys as _sys, tarfile as _tar, traceback as _tb

W = "/kaggle/working"


def main():
    """Install deps, unpack his src/ber, run the EDA; never fail the kernel (Kaggle drops outputs of failed runs)."""
    metrics = {"n_sample": N_SAMPLE}
    try:
        _tar.open(fileobj=_io.BytesIO(_b64.b64decode(BLOB)), mode="r:gz").extractall(W)
        _sys.path.insert(0, f"{W}/code/src")
        run("/kaggle/input", N_SAMPLE, f"{W}/sib_eda.md", W, metrics)
        metrics["status"] = "ok"
    except BaseException:
        metrics["status"] = "error"
        metrics["traceback"] = _tb.format_exc()
        print(metrics["traceback"], flush=True)
    finally:
        metrics["runtime_s"] = round(time.time() - T0)
        _sp.run(f"rm -rf {W}/code", shell=True)
        _json.dump(metrics, open(f"{W}/metrics.json", "w"), indent=1, default=str)
        print("SIB_EDA_DONE", metrics.get("status"), flush=True)


N_SAMPLE = NSAMPLE
BLOB = "BLOBDATA"
if __name__ == "__main__":
    main()
'''


def make_blob():
    """Tar+base64 the read-only copy of his src/ber (no caches)."""
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as t:
        t.add(os.path.join(HERE, "code"), arcname="code", filter=lambda x: None if "__pycache__" in x.name else x)
    return base64.b64encode(buf.getvalue()).decode()


if __name__ == "__main__":
    # deps must be installed before eda.py's module-level imports run
    header = ('import subprocess as _s0\n'
              '_s0.run("pip install -q -U polars rapidfuzz 2>&1 | tail -1", shell=True)\n')
    body = header + open(os.path.join(HERE, "eda.py")).read()
    w = WRAPPER.replace("NSAMPLE", str(N_SAMPLE)).replace("BLOBDATA", make_blob())
    open(os.path.join(HERE, "script.py"), "w").write(body + w)
    print("script.py written")
