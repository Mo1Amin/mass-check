"""
Run this file to train the model and open the website.

    python run.py

1. Trains the model (model/train.py) and saves model/model.json.
2. Starts a small local web server for this folder.
3. Opens the page in your browser. The page reads model/model.json,
   so it uses the weights you just trained.

Press Ctrl+C in this window to stop the server.
"""
import http.server
import os
import subprocess
import sys
import threading
import webbrowser
from pathlib import Path

HERE = Path(__file__).resolve().parent


def train():
    """Retrain if pandas and scikit-learn are installed; otherwise keep the saved model."""
    try:
        import pandas  # noqa: F401
        import sklearn  # noqa: F401
    except ImportError:
        print("pandas / scikit-learn not installed: using the saved model/model.json.")
        print("To retrain, run:  pip install pandas scikit-learn\n")
        return
    # train.py sits in model/ in the repo, or next to this file in a flat folder.
    script = next(p for p in (HERE / "model" / "train.py", HERE / "train.py") if p.exists())
    print("Training the model...\n", flush=True)
    # MASSCHECK_NO_SERVE stops train.py from opening the site itself; this file does that.
    env = dict(os.environ, MASSCHECK_NO_SERVE="1")
    subprocess.run([sys.executable, str(script)], check=True, env=env)
    print(flush=True)


def serve(open_browser=None):
    if open_browser is None:
        open_browser = "--no-open" not in sys.argv
    class Quiet(http.server.SimpleHTTPRequestHandler):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, directory=str(HERE), **kwargs)

        def log_message(self, *args):  # keep the console readable
            pass

    # Port 0 lets the system pick any free port.
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Quiet)
    url = f"http://127.0.0.1:{server.server_address[1]}/"
    print(f"Website running at {url}", flush=True)
    print("Press Ctrl+C to stop.", flush=True)
    if open_browser:
        threading.Timer(0.5, webbrowser.open, args=(url,)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped.")
    finally:
        server.server_close()


if __name__ == "__main__":
    train()
    serve()
