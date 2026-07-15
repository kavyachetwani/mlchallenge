"""Build kernels/<run>/script.py = <main>.py with src/syn embedded as a tarball (extracted to /kaggle/working/syn and
put on sys.path at start-up).

  python build.py <main.py> <run_id>
"""
import base64, io, os, sys, tarfile

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "..", "..", "src", "syn")


def make_blob():
    """Tar+base64 src/syn (no caches)."""
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as t:
        t.add(SRC, arcname="syn", filter=lambda x: None if "__pycache__" in x.name else x)
    return base64.b64encode(buf.getvalue()).decode()


def build(main_file, run_id):
    """Prepend the extraction preamble to the main file and write kernels/<run_id>/script.py."""
    body = open(os.path.join(HERE, main_file)).read()
    doc_end = body.index('"""', 3) + 3
    pre = ('\nimport base64 as _b64, io as _io, sys as _sys, tarfile as _tar, subprocess as _sp\n'
           '_sp.run("pip install -q rapidfuzz indic_transliteration 2>&1 | tail -1", shell=True)\n'
           f'_BLOB = "{make_blob()}"\n'
           '_tar.open(fileobj=_io.BytesIO(_b64.b64decode(_BLOB)), mode="r:gz").extractall("/kaggle/working")\n'
           '_sys.path.insert(0, "/kaggle/working/syn")\n')
    code = body[:doc_end] + pre + body[doc_end:]
    out = os.path.join(HERE, "..", run_id, "script.py")
    open(out, "w").write(code)
    compile(code, out, "exec")
    print("written", out, len(code) // 1024, "KB")


if __name__ == "__main__":
    build(sys.argv[1], sys.argv[2])
