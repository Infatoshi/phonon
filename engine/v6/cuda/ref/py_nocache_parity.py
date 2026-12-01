"""Eval tooling only: run parity_v12.py with the Python server's prefix cache disabled (full prefill every clip).
  python ref/py_nocache_parity.py OUT_JSON
"""
import runpy
import sys

sys.path.insert(0, "/data/phonon/serve")
import anvil_server as S  # noqa: E402

_orig = S.Phonon.transcribe


def _nocache(self, wav, **kw):
    kw["prefix_cache"] = False
    return _orig(self, wav, **kw)


S.Phonon.transcribe = _nocache
sys.argv = ["parity_v12.py", "/data/phonon/serve", "/data/phonon/models/phonon_frontier_v6_e80_q4_g64", "trained",
            sys.argv[1], "--spec", "--spec-k", "8"]
runpy.run_path("/data/phonon/serve/testdata/parity_v12.py", run_name="__main__")
