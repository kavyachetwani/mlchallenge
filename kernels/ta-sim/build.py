"""Build kernels/ta-sim/script.py = sim_main.py + his src/ber (unmodified copy from ../ta-regen-train/code/src) as a tarball."""
import base64, io, os, tarfile

HERE = os.path.dirname(os.path.abspath(__file__))


def make_blob():
    """Tar+base64 his src/ber (no caches) under code/src."""
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as t:
        t.add(os.path.join(HERE, "..", "ta-regen-train", "code", "src"), arcname="code/src",
              filter=lambda x: None if "__pycache__" in x.name else x)
    return base64.b64encode(buf.getvalue()).decode()


if __name__ == "__main__":
    body = open(os.path.join(HERE, "sim_main.py")).read()
    head, tail = body.split('\nif __name__ == "__main__":', 1)
    open(os.path.join(HERE, "script.py"), "w").write(head + f'\nBLOB = "{make_blob()}"\n\nif __name__ == "__main__":' + tail)
    print("script.py written")
