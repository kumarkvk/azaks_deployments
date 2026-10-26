import socket

import pytest

from helpers import random_market


@pytest.fixture(scope="session")
def market():
    return random_market()


@pytest.fixture(scope="session", autouse=True)
def no_network():
    """NSE and Yahoo are stubbed wherever they are used; a real connection attempt anywhere fails the run."""
    attempts = []

    def refuse(*args, **kwargs):
        attempts.append(args)
        raise ConnectionRefusedError("tests must not use the network")

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(socket.socket, "connect", refuse)
        yield
    assert not attempts, f"{len(attempts)} network connection attempt(s) during the test run: {attempts[:3]}"
