import socket

import pytest


def test_unit_network_guard_rejects_external_dns_and_tcp():
    with pytest.raises(OSError, match="blocks non-loopback"):
        socket.getaddrinfo("example.invalid", 443)
    with socket.socket() as sock, pytest.raises(OSError, match="blocks non-loopback"):
        sock.connect(("192.0.2.1", 443))
