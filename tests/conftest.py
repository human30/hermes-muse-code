import ipaddress
import socket

import pytest


def _allow_loopback(host):
    if host in (None, "", "localhost", b"localhost"):
        return
    try:
        address = ipaddress.ip_address(host.decode() if isinstance(host, bytes) else host)
    except (ValueError, TypeError):
        raise OSError("pytest blocks non-loopback networking") from None
    if not address.is_loopback:
        raise OSError("pytest blocks non-loopback networking")


@pytest.fixture(autouse=True)
def loopback_only(monkeypatch):
    """Only permit synthetic loopback peers; never resolve external names."""
    connect, connect_ex, sendto = socket.socket.connect, socket.socket.connect_ex, socket.socket.sendto
    getaddrinfo, gethostbyname, gethostbyname_ex = socket.getaddrinfo, socket.gethostbyname, socket.gethostbyname_ex

    def guard_peer(original):
        def guarded(sock, address):
            if sock.family in (socket.AF_INET, socket.AF_INET6):
                _allow_loopback(address[0])
            return original(sock, address)

        return guarded

    def guarded_sendto(sock, *args):
        if sock.family in (socket.AF_INET, socket.AF_INET6):
            _allow_loopback(args[-1][0])
        return sendto(sock, *args)

    def guard_resolver(original):
        def guarded(host, *args, **kwargs):
            _allow_loopback(host)
            return original(host, *args, **kwargs)

        return guarded

    monkeypatch.setattr(socket.socket, "connect", guard_peer(connect))
    monkeypatch.setattr(socket.socket, "connect_ex", guard_peer(connect_ex))
    monkeypatch.setattr(socket.socket, "sendto", guarded_sendto)
    monkeypatch.setattr(socket, "getaddrinfo", guard_resolver(getaddrinfo))
    monkeypatch.setattr(socket, "gethostbyname", guard_resolver(gethostbyname))
    monkeypatch.setattr(socket, "gethostbyname_ex", guard_resolver(gethostbyname_ex))
    for env in ("http_proxy", "https_proxy", "all_proxy", "no_proxy", "HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "NO_PROXY"):
        monkeypatch.delenv(env, raising=False)
