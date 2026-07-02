"""Build kernels/<run>/script.py = s3lib.py + <main>.py + his src/ber (unmodified, from his repo) as an embedded tarball.

  python build.py repro_main.py s3-repro
"""
import base64, io, os, sys, tarfile

HERE = os.path.dirname(os.path.abspath(__file__))
HIS_SRC = "/Users/kavyachetwani/Desktop/Amazon-ML-Challenge/src"


def make_blob():
    """Tar+base64 his src/ber (no caches) under code/src."""
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as t:
        t.add(HIS_SRC, arcname="code/src", filter=lambda x: None if "__pycache__" in x.name else x)
    return base64.b64encode(buf.getvalue()).decode()


def build(main_file, run_id):
    """Inline s3lib into the main file (replacing its star import) and append the blob constant."""
    lib = open(os.path.join(HERE, "s3lib.py")).read()
    body = open(os.path.join(HERE, main_file)).read()
    body = body.replace("from s3lib import *  # noqa: F401,F403  (inlined by build.py)", "")
    doc, rest = body.split('"""', 2)[1], body.split('"""', 2)[2]
    head, tail = rest.split('\nif __name__ == "__main__":', 1)
    code = f'"""{doc}"""\n' + lib + "\n# ---------------- run-specific code ----------------\n" + head + \
           f'\nBLOB = "{make_blob()}"\n\nif __name__ == "__main__":' + tail
    out = os.path.join(HERE, "..", run_id, "script.py")
    open(out, "w").write(code)
    compile(code, out, "exec")
    print("written", out, len(code) // 1024, "KB")


if __name__ == "__main__":
    build(sys.argv[1], sys.argv[2])
