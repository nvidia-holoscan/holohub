# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Registered sources must connect only to the public addresses they validated."""

from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import os
from pathlib import Path
import shutil
import socket
import ssl
import subprocess
import tempfile
import threading
import unittest
from unittest.mock import Mock, patch
from urllib.parse import urlsplit

from utilities import validate_sources as sources
from utilities import registry_requests
from utilities import source_network as network


def address_info(address, port=443):
    family = socket.AF_INET6 if ":" in address else socket.AF_INET
    target = (address, port, 0, 0) if family == socket.AF_INET6 else (address, port)
    return family, socket.SOCK_STREAM, socket.IPPROTO_TCP, "", target


@contextmanager
def transport(responses, resolutions):
    """Exercise urllib and TLS setup while replacing only DNS and the wire."""
    connections, tls_names = [], []
    responses = iter(responses)

    class Socket:
        def __init__(self, *args):
            self.target = None
            self.sent = b""
            connections.append(self)

        def connect(self, target):
            self.target = target

        def settimeout(self, timeout):
            pass

        def setsockopt(self, *args):
            pass

        def sendall(self, data):
            self.sent += data

        def makefile(self, *args):
            return io.BytesIO(next(responses))

        def close(self):
            pass

    def wrap_socket(context, sock, *, server_hostname, **kwargs):
        tls_names.append(server_hostname)
        return sock

    with patch.object(socket, "getaddrinfo", side_effect=resolutions) as resolve, \
            patch.object(socket, "socket", Socket), \
            patch.object(ssl.SSLContext, "wrap_socket", wrap_socket), \
            patch.dict(os.environ, {"https_proxy": "", "HTTPS_PROXY": "", "all_proxy": "", "ALL_PROXY": ""}):
        yield connections, tls_names, resolve


OK = b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\n\r\n{}"


class SourceNetworkTests(unittest.TestCase):
    def test_ambiguous_urls_and_non_https_schemes_are_rejected(self):
        for url in ("http://example.org", "file:///tmp/metadata.json", "ssh://example.org/repo",
                    "https://user@example.org", "https://example.org\\@127.0.0.1",
                    "https://%31%32%37.0.0.1", "https://[fe80::1%25eth0]", "https://example.org:0",
                    "https://example.org:65536", "https://exam\nple.org", "https://éxample.org"):
            with self.subTest(url=url), self.assertRaises(ValueError):
                network.https_endpoint(url)

    def test_numeric_loopback_spellings_are_rejected(self):
        for host in ("127.0.0.1", "127.1", "2130706433", "0x7f000001", "::1", "::ffff:127.0.0.1"):
            with self.subTest(host=host), self.assertRaisesRegex(ValueError, "public"):
                network.public_addresses(host, 443)

    def test_hosted_rejects_nonpublic_addresses_before_connecting(self):
        for address in ("127.0.0.1", "10.0.0.1", "169.254.169.254", "100.64.0.1", "224.0.0.1",
                        "::1", "fc00::1", "fe80::1", "fec0::1", "ff02::1", "::ffff:127.0.0.1",
                        "64:ff9b::a00:1", "2002:7f00:1::"):
            with self.subTest(address=address), transport([OK], [[address_info(address)]]) as (connections, _, _):
                with self.assertRaisesRegex(ValueError, "public"):
                    sources.HostedSource({"url": "https://source.example/metadata.json"}).read("metadata.json")
                self.assertEqual([], connections)

    def test_hosted_connects_to_validated_address_without_resolving_again(self):
        for address in ("93.184.215.14", "2606:4700:4700::1111"):
            with self.subTest(address=address), transport(
                [OK], [[address_info(address)], [address_info("127.0.0.1")]],
            ) as (connections, tls_names, resolve):
                self.assertEqual(b"{}", sources.HostedSource({"url": "https://source.example"}).read("metadata.json"))
                self.assertEqual(address, connections[0].target[0])
                self.assertEqual(1, resolve.call_count)
                self.assertEqual(["source.example"], tls_names)
                self.assertIn(b"Host: source.example\r\n", connections[0].sent)

    def test_mixed_public_and_private_dns_answers_are_rejected(self):
        with transport([OK], [[address_info("93.184.215.14"), address_info("10.0.0.1")]]) as (connections, _, _):
            with self.assertRaisesRegex(ValueError, "public"):
                sources.HostedSource({"url": "https://source.example"}).read("metadata.json")
            self.assertEqual([], connections)

    def test_connection_tries_ipv4_when_ipv6_socket_creation_fails(self):
        sock = Mock()
        with patch.object(socket, "getaddrinfo", return_value=[
            address_info("2606:4700:4700::1111"), address_info("93.184.215.14"),
        ]) as resolve, patch.object(socket, "socket", side_effect=[OSError("IPv6 unavailable"), sock]):
            self.assertIs(sock, network.public_connection(("source.example", 443), 30))
        resolve.assert_called_once()
        sock.connect.assert_called_once_with(("93.184.215.14", 443))
        sock.close.assert_not_called()

    def test_connection_rejects_site_local_addresses_before_creating_socket(self):
        with patch.object(socket, "getaddrinfo", return_value=[address_info("fec0::1")]), \
                patch.object(socket, "socket") as create_socket:
            with self.assertRaisesRegex(ValueError, "public"):
                network.public_connection(("source.example", 443), 30)
            create_socket.assert_not_called()

    def test_connection_closes_failed_sockets_and_preserves_the_last_error(self):
        errors = [OSError("IPv6 unreachable"), OSError("IPv4 unreachable")]
        sockets = [Mock(), Mock()]
        for sock, error in zip(sockets, errors):
            sock.connect.side_effect = error
        with patch.object(socket, "getaddrinfo", return_value=[
            address_info("2606:4700:4700::1111"), address_info("93.184.215.14"),
        ]), patch.object(socket, "socket", side_effect=sockets):
            with self.assertRaises(OSError) as raised:
                network.public_connection(("source.example", 443), 30)
        self.assertIs(errors[-1], raised.exception)
        for sock in sockets:
            sock.close.assert_called_once()

    def test_redirects_cannot_reach_private_hosts_or_downgrade_https(self):
        for target in ("https://127.0.0.1/private", "http://other.example/private", "/rebound"):
            redirect = f"HTTP/1.1 302 Found\r\nLocation: {target}\r\nContent-Length: 0\r\n\r\n".encode()
            with self.subTest(target=target), transport(
                [redirect, OK], [[address_info("93.184.215.14")], [address_info("127.0.0.1")]],
            ) as (connections, _, _):
                with self.assertRaises(ValueError):
                    sources.HostedSource({"url": "https://source.example"}).read("metadata.json")
                self.assertEqual(1, len(connections))

    def test_public_https_redirects_still_work_and_ignore_proxy_environment(self):
        redirect = b"HTTP/1.1 302 Found\r\nLocation: https://other.example/metadata.json\r\nContent-Length: 0\r\n\r\n"
        with transport([redirect, OK], [[address_info("93.184.215.14")]] * 2) as (connections, tls_names, resolve), \
                patch.dict(os.environ, {name: "http://127.0.0.1:8080" for name in (
                    "HTTPS_PROXY", "https_proxy", "HTTP_PROXY", "http_proxy", "ALL_PROXY", "all_proxy",
                )}):
            self.assertEqual(b"{}", sources.HostedSource({"url": "https://source.example"}).read("metadata.json"))
            self.assertEqual(["source.example", "other.example"], [call.args[0] for call in resolve.call_args_list])
            self.assertEqual(["source.example", "other.example"], tls_names)
            self.assertTrue(all(connection.target[0] == "93.184.215.14" for connection in connections))

    def test_git_config_pins_dns_and_disables_proxies_redirects_and_other_protocols(self):
        with patch.object(socket, "getaddrinfo", return_value=[address_info("93.184.215.14"), address_info("2606:4700:4700::1111")]):
            args = network.git_network_args("https://source.example:8443/repo.git")
        with tempfile.TemporaryDirectory() as directory:
            def config(key):
                return subprocess.check_output(["git", *args, "config", "--get", key], cwd=directory,
                                               env=network.git_environment(), text=True).strip()
            self.assertEqual("source.example:8443:93.184.215.14,[2606:4700:4700::1111]", config("http.curloptResolve"))
            self.assertEqual("false", config("http.followRedirects"))
            self.assertEqual("", config("http.proxy"))
            self.assertEqual("never", config("protocol.allow"))
            self.assertEqual("always", config("protocol.https.allow"))
            self.assertEqual("true", config("http.sslVerify"))

    def test_git_environment_cannot_override_network_policy(self):
        with patch.dict(os.environ, {"GIT_CONFIG_COUNT": "1", "GIT_SSL_NO_VERIFY": "1", "GIT_ALLOW_PROTOCOL": "file",
                                     "https_proxy": "http://127.0.0.1:8080", "ALL_PROXY": "http://127.0.0.1:8080"}):
            env = network.git_environment()
        for key in ("GIT_CONFIG_COUNT", "GIT_SSL_NO_VERIFY", "GIT_ALLOW_PROTOCOL", "https_proxy", "ALL_PROXY"):
            self.assertFalse(key in env, key)
        self.assertEqual(os.devnull, env["GIT_CONFIG_GLOBAL"])

    def test_git_requires_a_version_that_enforces_dns_pinning(self):
        with patch.object(socket, "getaddrinfo", return_value=[address_info("93.184.215.14")]), \
                patch.object(subprocess, "run", return_value=subprocess.CompletedProcess([], 0, "git version 2.36.0\n")):
            with self.assertRaisesRegex(ValueError, "Git 2.37"):
                network.git_network_args("https://source.example/repo.git")

    def test_git_rejects_site_local_addresses_before_running_commands(self):
        result = subprocess.CompletedProcess([], 0, "git version 2.39.5\n")
        with patch.object(socket, "getaddrinfo", return_value=[address_info("fec0::1")]), \
                patch.object(subprocess, "run", return_value=result) as run:
            with self.assertRaisesRegex(ValueError, "public"):
                network.git_network_args("https://source.example/repo.git")
            run.assert_not_called()

    def test_git_public_ipv6_literals_need_no_libcurl_hostname_override(self):
        with patch.object(socket, "getaddrinfo", return_value=[address_info("2606:4700:4700::1111")]):
            args = network.git_network_args("https://[2606:4700:4700::1111]/repo.git")
        self.assertFalse(any(arg.startswith("http.curloptResolve=") for arg in args))

    def test_default_branch_lookup_rejects_private_hosts(self):
        result = subprocess.CompletedProcess([], 0, "ref: refs/heads/main\tHEAD\n")
        with patch.object(socket, "getaddrinfo", return_value=[address_info("127.0.0.1")]), \
                patch.object(subprocess, "run", return_value=result) as run:
            with self.assertRaises(registry_requests.RequestError):
                registry_requests.default_branch("https://source.example/repo.git")
            run.assert_not_called()

    def test_git_rejects_nonpublic_addresses_before_running_commands(self):
        def command(args, **kwargs):
            if "cat-file" in args:
                return b"tree\n"
            if "rev-parse" in args:
                return b"a" * 40 + b"\n"
            return b""

        with tempfile.TemporaryDirectory() as directory, \
                patch.object(socket, "getaddrinfo", return_value=[address_info("127.0.0.1")]), \
                patch.object(sources, "run_command", side_effect=command) as run:
            with self.assertRaisesRegex(ValueError, "public"):
                sources.GitSource({"url": "https://source.example/repo.git", "ref": "main"}, Path(directory) / "repo.git")
            run.assert_not_called()

    def test_git_lazy_blob_reads_keep_the_original_network_restrictions(self):
        commands = []

        def command(args, **kwargs):
            commands.append(args)
            if "ls-tree" in args:
                return b"100644 blob " + b"a" * 40 + b"\tmetadata.json\0"
            if "rev-parse" in args:
                return b"b" * 40 + b"\n"
            if "cat-file" in args:
                return b"tree\n" if "-t" in args else b"2\n" if "-s" in args else b"{}"
            return b""

        with tempfile.TemporaryDirectory() as directory, \
                patch.object(socket, "getaddrinfo", return_value=[address_info("93.184.215.14")]) as resolve, \
                patch.object(sources, "run_command", side_effect=command):
            source = sources.GitSource({"url": "https://source.example/repo.git", "ref": "main"}, Path(directory) / "repo.git")
            resolve.side_effect = AssertionError("lazy reads must reuse the original address pin")
            self.assertEqual(b"{}", source.read("metadata.json"))
        self.assertTrue(any("fetch" in command for command in commands))
        self.assertTrue(any("blob" in command for command in commands))
        for command in commands:
            self.assertIn("http.curloptResolve=source.example:443:93.184.215.14", command)
            self.assertIn("http.followRedirects=false", command)
            self.assertIn("http.proxy=", command)
            self.assertIn("protocol.allow=never", command)

    @unittest.skipUnless(shutil.which("openssl"), "openssl is required for the local HTTPS fixture")
    def test_real_git_https_fetches_deferred_blobs_using_the_address_pin(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            repo = root / "upstream.git"
            env = network.git_environment()

            def git(*args, input=None):
                return subprocess.run([
                    "git", "-c", "user.name=Source Test", "-c", "user.email=source-test@example.org",
                    "--git-dir", str(repo), *args,
                ], input=input, env=env, text=True, capture_output=True, check=True, timeout=10).stdout.strip()

            git("init", "--bare", "--quiet")
            content = '{"fixture": "deferred metadata"}\n'
            blob = git("hash-object", "-w", "--stdin", input=content)
            tree = git("mktree", input=f"100644 blob {blob}\tmetadata.json\n")
            commit = git("commit-tree", tree, input="Source fixture\n")
            git("update-ref", "refs/heads/main", commit)
            git("config", "uploadpack.allowFilter", "true")
            git("config", "uploadpack.allowAnySHA1InWant", "true")
            certificate, key = root / "cert.pem", root / "key.pem"
            subprocess.run([
                "openssl", "req", "-x509", "-newkey", "rsa:2048", "-nodes", "-days", "1",
                "-keyout", str(key), "-out", str(certificate), "-subj", "/CN=source.invalid",
                "-addext", "subjectAltName=DNS:source.invalid",
            ], capture_output=True, check=True, timeout=10)
            requests = []

            class GitHandler(BaseHTTPRequestHandler):
                def log_message(self, *args):
                    pass

                def do_GET(self):
                    requests.append(self.path)
                    parts = urlsplit(self.path)
                    result = subprocess.run(["git", "http-backend"], input=self.rfile.read(
                        int(self.headers.get("Content-Length", "0")),
                    ), env={
                        **env, "GIT_PROJECT_ROOT": str(root), "GIT_HTTP_EXPORT_ALL": "1",
                        "PATH_INFO": parts.path, "QUERY_STRING": parts.query, "REQUEST_METHOD": self.command,
                        "CONTENT_TYPE": self.headers.get("Content-Type", ""),
                        "HTTP_GIT_PROTOCOL": self.headers.get("Git-Protocol", ""),
                    }, capture_output=True, check=True, timeout=10)
                    headers, _, body = result.stdout.partition(b"\r\n\r\n")
                    self.send_response(200)
                    for header in headers.decode().splitlines():
                        name, value = header.split(":", 1)
                        self.send_header(name, value.strip())
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)

                do_POST = do_GET

            context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
            context.minimum_version = ssl.TLSVersion.TLSv1_2
            context.load_cert_chain(certificate, key)
            with ThreadingHTTPServer(("127.0.0.1", 0), GitHandler) as server:
                server.socket = context.wrap_socket(server.socket, server_side=True)
                thread = threading.Thread(target=server.serve_forever, daemon=True)
                thread.start()
                try:
                    port = server.server_address[1]
                    original_args = sources.git_network_args

                    def fixture_args(url):
                        return [*original_args(url), "-c", f"http.sslCAInfo={certificate}"]

                    # Only the fixture address/trust root are substituted. Real
                    # Git must use the generated pin for the unresolvable host.
                    with patch.object(network, "public_addresses", return_value=[address_info("127.0.0.1", port)]), \
                            patch.object(sources, "git_network_args", side_effect=fixture_args):
                        source = sources.GitSource({"url": f"https://source.invalid:{port}/upstream.git", "ref": "main"},
                                                   root / "fetched.git")
                    objects = source._run("cat-file", "--batch-all-objects", "--batch-check=%(objectname)")
                    self.assertNotIn(blob, objects.decode().splitlines())
                    initial_requests = len(requests)
                    self.assertEqual(content.encode(), source.read("metadata.json"))
                    self.assertGreater(len(requests), initial_requests)
                finally:
                    server.shutdown()
                    thread.join()
