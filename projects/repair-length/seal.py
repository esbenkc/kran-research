"""Blind store for scored runs (PREREG blinding rule 3: no scored run is read before all scored runs are done).

A scored job writes every curve, run JSON, checkpoint and adapter under sealed/. The directory has mode 000 except
while the job itself writes or reads inside `with store.open():`. An accidental `cat`, `tail` or `grep` by anyone
then fails with 'Permission denied'. A deliberate read needs a chmod; unblind.py is the only script that does one, and
it refuses until the scored job has written its ALLDONE marker. This is a tripwire for accidents, not cryptography.

With on=False (smoke runs on seeds outside the scored list) the store is a plain directory.
"""
import os
from contextlib import contextmanager
from pathlib import Path


class Store:
    def __init__(self, path, on: bool):
        self.path, self.on, self.depth = Path(path), on, 0
        if on and self.path.exists():
            os.chmod(self.path, 0o700)
        self.path.mkdir(parents=True, exist_ok=True)
        if on:
            os.chmod(self.path, 0)

    @contextmanager
    def open(self):
        if self.on and self.depth == 0:
            os.chmod(self.path, 0o700)
        self.depth += 1
        try:
            yield self.path
        finally:
            self.depth -= 1
            if self.on and self.depth == 0:
                os.chmod(self.path, 0)
