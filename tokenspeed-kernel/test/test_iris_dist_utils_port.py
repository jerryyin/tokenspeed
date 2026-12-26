# Copyright (c) 2026 LightSeek Foundation
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in
# all copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

"""iris_dist_utils.get_open_port: TOKENSPEED_TEST_PORT_RANGE keeps the Iris
tests' rendezvous port in a port block."""

import socket

import pytest
from iris_dist_utils import get_open_port


def test_the_os_picks_a_port_without_a_range(monkeypatch):
    monkeypatch.delenv("TOKENSPEED_TEST_PORT_RANGE", raising=False)
    assert 0 < get_open_port() < 65536


def test_a_range_gives_its_first_free_port(monkeypatch):
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as held:
        held.bind(("", 0))
        busy = held.getsockname()[1]
        monkeypatch.setenv("TOKENSPEED_TEST_PORT_RANGE", f"{busy}-{busy + 40}")
        port = get_open_port()
    assert busy < port <= busy + 40


def test_a_malformed_range_is_refused(monkeypatch):
    monkeypatch.setenv("TOKENSPEED_TEST_PORT_RANGE", "27000")
    with pytest.raises(ValueError):
        get_open_port()
