"""Offline suite permits only the in-process tests' loopback collector."""

import ipaddress
import socket

import pytest


@pytest.fixture(autouse=True)
def no_external_network(monkeypatch):
    def check_host(host):
        if host != "localhost" and not ipaddress.ip_address(host).is_loopback:
            raise AssertionError("External network calls are forbidden during offline tests")

    getaddrinfo = socket.getaddrinfo

    def resolve(host, *args, **kwargs):
        if host:
            check_host(host)
        return getaddrinfo(host, *args, **kwargs)

    def guard(method):
        def connect(sock, address):
            if sock.family in (socket.AF_INET, socket.AF_INET6):
                check_host(address[0])
            return method(sock, address)
        return connect

    monkeypatch.setattr(socket, "getaddrinfo", resolve)
    monkeypatch.setattr(socket.socket, "connect", guard(socket.socket.connect))
    monkeypatch.setattr(socket.socket, "connect_ex", guard(socket.socket.connect_ex))
