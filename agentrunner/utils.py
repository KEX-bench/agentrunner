"""Shared utility functions."""

from __future__ import annotations

import random
import socket
import string

import psutil


def find_free_ports(n: int = 3) -> list[int]:
    """Return *n* distinct free TCP ports by binding to port 0."""
    ports: list[int] = []
    sockets: list[socket.socket] = []
    try:
        while len(ports) < n:
            s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            s.bind(("", 0))
            s.listen(1)
            port = s.getsockname()[1]
            if port not in ports:
                ports.append(port)
                sockets.append(s)
            else:
                s.close()
    finally:
        for s in sockets:
            s.close()
    return ports


def random_string(length: int = 16) -> str:
    """Return a random ASCII string of the given length."""
    return "".join(random.choices(string.ascii_letters, k=length))


def kill_process_tree(pid: int) -> None:
    """Kill a process and all its children."""
    try:
        parent = psutil.Process(pid)
        children = parent.children(recursive=True)
        for child in children:
            child.kill()
        parent.kill()
    except psutil.NoSuchProcess:
        pass
