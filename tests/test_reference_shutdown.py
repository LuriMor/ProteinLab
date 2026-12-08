from pathlib import Path
from threading import Event, Thread
from time import monotonic, sleep
from typing import NoReturn

import pytest

from proteinlab.backend.reference_provider import ReferenceProvider, ReferenceProviderError


class _BlockingProvider(ReferenceProvider):
    def __init__(self, marker: Path) -> None:
        super().__init__()
        self.marker = marker

    def fetch(self, sequence: str) -> NoReturn:
        self.marker.write_text(sequence)
        sleep(30)
        raise AssertionError("Reference retrieval should have been interrupted")


class _UnavailableProvider(ReferenceProvider):
    def fetch(self, sequence: str) -> NoReturn:
        raise ReferenceProviderError("esmfold_timeout", "Timed out while fetching reference")


def test_shutdown_interrupts_active_reference_fetch(tmp_path):
    provider = _BlockingProvider(tmp_path / "reference-started")
    stopping = Event()
    outcomes = []
    fetch = Thread(target=lambda: outcomes.append(provider.fetch_interruptibly("ACDE", stopping)))
    fetch.start()
    try:
        deadline = monotonic() + 8
        while not provider.marker.is_file() and monotonic() < deadline:
            sleep(0.025)
        assert provider.marker.read_text() == "ACDE"
    finally:
        stopping.set()
        fetch.join(timeout=3)
    assert not fetch.is_alive()
    assert outcomes == [None]


def test_reference_provider_failure_preserves_the_original_code():
    with pytest.raises(ReferenceProviderError) as error:
        _UnavailableProvider().fetch_interruptibly("ACDE", Event())
    assert error.value.code == "esmfold_timeout"
