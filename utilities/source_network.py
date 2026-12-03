# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""HTTPS source retrieval restricted to validated, public network addresses."""

from http.client import HTTPSConnection
import ipaddress
import os
import re
import socket
import subprocess
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, HTTPSHandler, ProxyHandler, build_opener


def https_endpoint(url):
    """Reject ambiguous authorities before Python or libcurl interprets them."""
    if any(ord(character) <= 32 or ord(character) == 127 for character in url) or "\\" in url:
        raise ValueError("source URL must be an HTTPS URL without whitespace or backslashes")
    parts = urlsplit(url)
    host = parts.hostname
    if parts.scheme != "https" or not host or parts.username is not None or parts.password is not None:
        raise ValueError("source URL must use HTTPS without credentials")
    # Percent escapes, zone IDs, and Unicode hostnames can be interpreted
    # differently by URL parsers. International names must use ASCII IDNA form.
    if not re.fullmatch(r"[a-zA-Z0-9_.:-]+", host) or host.startswith(("-", ".")):
        raise ValueError("source URL must use an unescaped ASCII hostname or IP address")
    port = parts.port if parts.port is not None else 443
    if port == 0:
        raise ValueError("source URL port must be between 1 and 65535")
    return host, port


def public_addresses(host, port):
    """Resolve once and reject the whole answer if any destination is nonpublic."""
    addresses = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM, proto=socket.IPPROTO_TCP)
    if not addresses:
        raise ValueError(f"source host {host!r} has no public addresses")
    for family, _, _, _, target in addresses:
        address = ipaddress.ip_address(target[0])
        # is_global alone includes multicast, site-local and some IPv6 transition ranges.
        if (family not in (socket.AF_INET, socket.AF_INET6)
                or not address.is_global or address.is_multicast or address.is_reserved
                or getattr(address, "is_site_local", False)
                or getattr(address, "sixtofour", None) is not None
                or getattr(address, "teredo", None) is not None
                or "%" in target[0]):
            raise ValueError(f"source host {host!r} must resolve only to public addresses")
    return addresses


def public_connection(endpoint, timeout, source_address=None):
    """Connect to a validated numeric sockaddr, with no second DNS lookup."""
    addresses = public_addresses(*endpoint)
    last_error = OSError("no public source address could be connected")
    for family, socktype, proto, _, target in addresses:
        sock = None
        try:
            sock = socket.socket(family, socktype, proto)
            if timeout is not socket._GLOBAL_DEFAULT_TIMEOUT:
                sock.settimeout(timeout)
            if source_address:
                sock.bind(source_address)
            sock.connect(target)
            return sock
        except OSError as error:
            if sock is not None:
                sock.close()
            last_error = error
    raise last_error


class PublicHTTPSConnection(HTTPSConnection):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        # HTTPSConnection retains the original hostname for TLS verification/SNI.
        self._create_connection = public_connection


class PublicHTTPSHandler(HTTPSHandler):
    def https_open(self, request):
        https_endpoint(request.full_url)
        return self.do_open(PublicHTTPSConnection, request, context=self._context)


class HTTPSRedirectHandler(HTTPRedirectHandler):
    def redirect_request(self, request, response, code, message, headers, new_url):
        https_endpoint(new_url)
        return super().redirect_request(request, response, code, message, headers, new_url)


def urlopen(url, *, timeout):
    """Open public HTTPS content; redirects use the same guarded transport."""
    https_endpoint(url)
    return build_opener(ProxyHandler({}), PublicHTTPSHandler(), HTTPSRedirectHandler()).open(url, timeout=timeout)


def git_environment():
    """Keep caller configuration from changing Git transports or destinations."""
    env = {key: value for key, value in os.environ.items()
           if not key.startswith("GIT_") and key.lower() not in ("http_proxy", "https_proxy", "all_proxy", "no_proxy")}
    env.update(GIT_TERMINAL_PROMPT="0", GIT_CONFIG_NOSYSTEM="1", GIT_CONFIG_GLOBAL=os.devnull)
    return env


def git_network_args(url):
    """Pin Git's connections, including lazy fetches, to this public endpoint."""
    host, port = https_endpoint(url)
    addresses = public_addresses(host, port)
    # Older Git silently ignores unknown -c keys, including curloptResolve.
    try:
        version = subprocess.run(["git", "--version"], env=git_environment(), capture_output=True,
                                 text=True, check=True, timeout=10).stdout
    except (OSError, subprocess.SubprocessError) as error:
        raise ValueError(f"could not verify Git version: {error}") from error
    match = re.search(r"\b(\d+)\.(\d+)", version)
    if not match or tuple(map(int, match.groups())) < (2, 37):
        raise ValueError("public source retrieval requires Git 2.37 or newer")
    args = ["-c", "core.hooksPath=/dev/null", "-c", "protocol.allow=never", "-c", "protocol.https.allow=always",
            "-c", "http.proxy=", "-c", "http.followRedirects=false", "-c", "http.sslVerify=true"]
    try:
        ipaddress.ip_address(host)
    except ValueError:
        # Permanent entries do not expire and fall back to an unchecked lookup.
        # Literal IP URLs need no DNS pin (older libcurl cannot pin IPv6 HOSTs).
        pinned = dict.fromkeys(f"[{target[0]}]" if family == socket.AF_INET6 else target[0]
                               for family, _, _, _, target in addresses)
        args.extend(["-c", f"http.curloptResolve={host}:{port}:{','.join(pinned)}"])
    return args
