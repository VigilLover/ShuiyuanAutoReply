"""Bounded downloads that connect only to validated public addresses."""

import asyncio
import ipaddress
import socket
from collections.abc import Collection, Mapping
from urllib.parse import urljoin, urlsplit

import aiohttp
from aiohttp.abc import AbstractResolver
from aiohttp.helpers import is_ip_address

from shuiyuan_auto_reply.infrastructure.image_transport import encoded_image_url

_REDIRECTS = {301, 302, 303, 307, 308}
_MAX_REDIRECTS = 4


def _is_public_address(address: str) -> bool:
    ip = ipaddress.ip_address(address)
    mapped = getattr(ip, "ipv4_mapped", None)
    if mapped is not None:
        ip = mapped
    return ip.is_global and not ip.is_multicast and not ip.is_reserved


def public_host(url: str) -> str:
    """Validate an HTTP URL and normalize its hostname for policy checks."""
    if "\\" in url or any(ord(char) < 32 or ord(char) == 127 for char in url):
        raise ValueError("网页地址包含无效字符")
    try:
        parsed = urlsplit(url)
        port = parsed.port
    except ValueError as exc:
        raise ValueError("网页地址或端口无效") from exc
    host = (parsed.hostname or "").lower().rstrip(".")
    if (
        parsed.scheme not in {"http", "https"}
        or not host
        or "%" in host
        or port == 0
        or parsed.username is not None
        or parsed.password is not None
    ):
        raise ValueError("仅接受不含登录凭据的 HTTP 或 HTTPS 地址")
    try:
        address = ipaddress.ip_address(host)
    except ValueError:
        try:
            domain = host.encode("idna").decode("ascii").lower().rstrip(".")
        except UnicodeError as exc:
            raise ValueError("网页域名无效") from exc
        # aiohttp bypasses the resolver for anything that looks like an IP.
        if not domain or is_ip_address(domain):
            raise ValueError("IP 地址格式无效")
        return domain
    if not _is_public_address(str(address)):
        raise ValueError("禁止访问非公网地址")
    return host


class PublicResolver(AbstractResolver):
    """Give aiohttp the exact numeric addresses that passed validation."""

    async def resolve(self, host: str, port: int = 0, family: int = socket.AF_UNSPEC):
        rows = await asyncio.get_running_loop().getaddrinfo(
            host, port, family=family, type=socket.SOCK_STREAM
        )
        if not rows or any(not _is_public_address(row[4][0]) for row in rows):
            raise ValueError("DNS 解析到了非公网地址")
        return [
            {
                "hostname": host,
                "host": address[0],
                "port": address[1],
                "family": address_family,
                "proto": protocol,
                "flags": socket.AI_NUMERICHOST,
            }
            for address_family, _, protocol, _, address in rows
        ]

    async def close(self) -> None:
        return None


async def download_public(
    url: str,
    *,
    max_bytes: int,
    headers: Mapping[str, str],
    blocked_hosts: Collection[str],
) -> tuple[bytes, str]:
    """Download one resource over HTTP(S) with a limit across all redirects."""
    connector = aiohttp.TCPConnector(resolver=PublicResolver(), use_dns_cache=False)
    async with (
        asyncio.timeout(60),
        aiohttp.ClientSession(
            connector=connector,
            timeout=aiohttp.ClientTimeout(total=None, connect=10),
            cookie_jar=aiohttp.DummyCookieJar(),
            trust_env=False,
            auto_decompress=False,
            headers={**headers, "Accept-Encoding": "identity"},
        ) as client,
    ):
        current = url
        for redirect_count in range(_MAX_REDIRECTS + 1):
            host = public_host(current)
            if host in blocked_hosts:
                raise ValueError("该站点须通过已认证的论坛工具读取")
            target = encoded_image_url(current)
            if target.raw_host != host:
                target = target.with_host(host)
            async with client.get(target, allow_redirects=False) as response:
                if response.status in _REDIRECTS:
                    if redirect_count == _MAX_REDIRECTS:
                        raise ValueError("图片重定向次数过多")
                    location = response.headers.get("Location")
                    if not location:
                        raise ValueError("图片重定向缺少目标地址")
                    current = urljoin(current, location)
                    continue
                response.raise_for_status()
                if (
                    response.content_length is not None
                    and response.content_length > max_bytes
                ):
                    raise ValueError("图片大小超过限制")
                data = bytearray()
                async for chunk in response.content.iter_chunked(64 * 1024):
                    if len(data) + len(chunk) > max_bytes:
                        raise ValueError("图片大小超过限制")
                    data.extend(chunk)
                return bytes(data), response.headers.get("Content-Type", "")
    raise ValueError("未收到图片响应")
