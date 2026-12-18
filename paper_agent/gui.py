import cgi
import json
import os
import queue as queue_lib
import re
import shutil
import socket
import subprocess
import threading
import time
import uuid
from asyncio import CancelledError
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Callable
from urllib.parse import quote, unquote, urlparse

import gradio as gr
import requests
from gradio_pdf import PDF
import logging
from logging.handlers import RotatingFileHandler

from paper_agent import __version__, sanitize_no_proxy_env
from paper_agent.config import ConfigManager
from paper_agent.harness.errors import is_recoverable_error, model_request_rejection_code
from paper_agent.harness.policy import DEFAULT_MAX_ASSETS
from paper_agent.harness.workflow import summarize_paper_detailed
from paper_agent.schemas.qa import SummaryRunResult

logger = logging.getLogger(__name__)
sanitize_no_proxy_env()

GUI_LOG_PATH = Path("paper_agent_files") / "paper_agent-gui.log"


def _configure_gui_file_logging() -> None:
    GUI_LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    resolved_path = GUI_LOG_PATH.resolve()
    if any(
        isinstance(handler, RotatingFileHandler)
        and getattr(handler, "baseFilename", None) == str(resolved_path)
        for handler in logger.handlers
    ):
        return
    file_handler = RotatingFileHandler(
        resolved_path,
        maxBytes=5 * 1024 * 1024,
        backupCount=3,
        encoding="utf-8",
    )
    file_handler.setLevel(logging.INFO)
    file_handler.setFormatter(
        logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s")
    )
    logger.addHandler(file_handler)
    logger.setLevel(min(logger.level or logging.INFO, logging.INFO))


_configure_gui_file_logging()


def _read_json_config(path: Path) -> dict:
    if not path.exists():
        return {}
    try:
        with path.open("r", encoding="utf-8") as handle:
            data = json.load(handle)
    except (OSError, json.JSONDecodeError):
        logger.exception("Could not load %s", path)
        return {}
    return data if isinstance(data, dict) else {}


def _load_gui_config() -> None:
    """Merge project config into memory without changing ConfigManager's file path."""
    project_root = Path(__file__).resolve().parent.parent
    merged = _read_json_config(project_root / "config.json")
    local_data = _read_json_config(project_root / "config.local.json")
    merged.update(
        {key: value for key, value in local_data.items() if value not in (None, "")}
    )
    ConfigManager.all().update(merged)


_load_gui_config()

# The following variable associate strings with page ranges
page_map = {
    "All": None,
    "First": [0],
    "First 5 pages": list(range(0, 5)),
    "Others": None,
}

# Check if this is a public demo, which has resource limits
flag_demo = False

# Limit resources
if ConfigManager.get("PAPER_AGENT_DEMO"):
    flag_demo = True
    page_map = {
        "First": [0],
        "First 20 pages": list(range(0, 20)),
    }
    client_key = ConfigManager.get("PAPER_AGENT_CLIENT_KEY")
    server_key = ConfigManager.get("PAPER_AGENT_SERVER_KEY")


# Configure about Gradio show keys
hidden_gradio_details: bool = bool(ConfigManager.get("HIDDEN_GRADIO_DETAILS"))


def get_config_or_env(key: str, default: str = "") -> str:
    value = ConfigManager.all().get(key) or os.environ.get(key)
    return str(value) if value else default


def get_config_bool_or_env(key: str, default: bool = False) -> bool:
    value = ConfigManager.all().get(key, os.environ.get(key))
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in {"1", "true", "yes", "on"}


# Public demo control
def verify_recaptcha(response):
    """
    This function verifies the reCAPTCHA response.
    """
    recaptcha_url = "https://www.google.com/recaptcha/api/siteverify"
    data = {"secret": server_key, "response": response}
    result = requests.post(recaptcha_url, data=data).json()
    return result.get("success")


DOWNLOAD_CHUNK_SIZE = 64 * 1024
DOWNLOAD_RETRIES = 3
PARALLEL_DOWNLOAD_CHUNK_SIZE = 256 * 1024
PARALLEL_DOWNLOAD_WORKERS = 4
DOWNLOAD_CONNECT_TIMEOUT = 25
DOWNLOAD_READ_TIMEOUT = 120
DOWNLOAD_HEADERS = {
    "User-Agent": "Mozilla/5.0 PaperAgent/0.1 (+https://github.com/whut09/paper_agent)",
    "Accept": "application/pdf,application/octet-stream,*/*",
}
INVALID_PAPER_URL_MESSAGE = (
    "请输入有效的论文 PDF 链接，例如 https://arxiv.org/pdf/2601.00001；"
    "论文标题不能直接作为链接下载。"
)
DownloadProgressCallback = Callable[[int, int | None], None]


def download_with_limit(
    url: str,
    save_path: Path,
    size_limit: int | None,
    progress_callback: DownloadProgressCallback | None = None,
    timeout: tuple[float, float] | None = None,
) -> str:
    """
    This function downloads a file from a URL and saves it to a specified path.

    Inputs:
        - url: The URL to download the file from
        - save_path: The path to save the file to
        - size_limit: The maximum size of the file to download

    Returns:
        - The path of the downloaded file
    """
    url = _validate_paper_url(url)
    local_result = _try_local_pdf_download(url, save_path, size_limit)
    if local_result:
        return local_result

    download_proxy = _download_proxy_config()
    curl_result = _try_curl_download(
        url, save_path, size_limit, download_proxy, progress_callback
    )
    if curl_result:
        return curl_result

    trust_env = _download_should_trust_env(url)
    parallel_result = _try_parallel_range_download(
        url,
        save_path,
        size_limit,
        trust_env,
        download_proxy,
        progress_callback,
    )
    if parallel_result:
        return parallel_result

    target: Path | None = None
    temp_target: Path | None = None
    last_error: requests.exceptions.RequestException | None = None
    timeout = timeout or _download_timeout()
    try:
        for mode, proxy, candidate_trust_env in _request_download_candidates(
            url, trust_env, download_proxy
        ):
            session = requests.Session()
            session.trust_env = candidate_trust_env
            if proxy:
                _set_session_proxy(session, proxy)

            for attempt in range(DOWNLOAD_RETRIES):
                resume_from = (
                    temp_target.stat().st_size
                    if temp_target and temp_target.exists()
                    else 0
                )
                headers = dict(DOWNLOAD_HEADERS)
                if resume_from:
                    headers["Range"] = f"bytes={resume_from}-"
                try:
                    logger.info("Downloading paper with requests (%s).", mode)
                    with session.get(
                        url, stream=True, timeout=timeout, headers=headers
                    ) as response:
                        response.raise_for_status()
                        if target is None:
                            target = save_path / _download_filename(url, response)
                            temp_target = target.with_name(f"{target.name}.part")
                            resume_from = (
                                temp_target.stat().st_size
                                if temp_target.exists()
                                else 0
                            )
                        if resume_from and response.status_code != 206:
                            temp_target.unlink(missing_ok=True)
                            resume_from = 0
                        expected_size = _download_expected_size(response, resume_from)
                        if size_limit and expected_size and expected_size > size_limit:
                            temp_target.unlink(missing_ok=True)
                            raise gr.Error("文件超过大小限制，请下载后使用文件上传。")
                        total_size = resume_from
                        if progress_callback:
                            progress_callback(total_size, expected_size)
                        mode_flag = "ab" if resume_from else "wb"
                        with open(temp_target, mode_flag) as file:
                            for chunk in response.iter_content(
                                chunk_size=DOWNLOAD_CHUNK_SIZE
                            ):
                                if not chunk:
                                    continue
                                total_size += len(chunk)
                                if size_limit and total_size > size_limit:
                                    temp_target.unlink(missing_ok=True)
                                    raise gr.Error(
                                        "文件超过大小限制，请下载后使用文件上传。"
                                    )
                                file.write(chunk)
                                if progress_callback:
                                    progress_callback(total_size, expected_size)
                        if expected_size and total_size < expected_size:
                            raise requests.exceptions.ChunkedEncodingError(
                                f"incomplete download: {total_size} bytes read, {expected_size} expected"
                            )
                        temp_target.replace(target)
                        return str(target)
                except requests.exceptions.RequestException as exc:
                    last_error = exc
                    logger.debug(
                        "requests download failed in %s mode, attempt %s/%s: %s",
                        mode,
                        attempt + 1,
                        DOWNLOAD_RETRIES,
                        exc,
                    )
                    if attempt + 1 >= DOWNLOAD_RETRIES:
                        break
                    time.sleep(0.8 * (attempt + 1))
            if temp_target and temp_target.exists():
                temp_target.unlink(missing_ok=True)
        raise last_error or requests.exceptions.ConnectionError("download failed")
    except gr.Error:
        raise
    except requests.exceptions.RequestException as exc:
        proxy_hint = ""
        if download_proxy:
            proxy_hint = (
                "当前论文下载请求已配置 PAPER_AGENT_DOWNLOAD_PROXY/PAPER_AGENT_DOWNLOAD_PROXIES，"
                "程序已自动展开并尝试 http、https、socks5h、socks5 等代理协议；"
                "如果代理链路不稳定，请检查代理地址，或先在浏览器下载 PDF 后使用文件上传。"
            )
        elif trust_env and (
            os.environ.get("HTTP_PROXY") or os.environ.get("HTTPS_PROXY")
        ):
            proxy_hint = (
                "当前检测到 HTTP_PROXY/HTTPS_PROXY，下载请求会尝试环境代理；"
                '如果代理不稳定，可以在 config.local.json 中设置 "PAPER_AGENT_DOWNLOAD_NO_PROXY": true 后重启，'
                "或改用文件上传。"
            )
        retry_hint = (
            "已自动重试并切换下载路径但仍失败；可以再次点击生成，或先在浏览器下载 PDF 后使用文件上传。"
            "如需等待更慢的站点，可提高 PAPER_AGENT_DOWNLOAD_CONNECT_TIMEOUT 或 "
            "PAPER_AGENT_DOWNLOAD_READ_TIMEOUT。"
        )
        if _looks_like_dns_failure(exc):
            retry_hint += (
                "当前错误是系统 DNS 解析失败；浏览器能打开通常是因为浏览器插件、DoH 或代理软件接管了 DNS，"
                "但 Python/curl 不会自动继承这条链路。程序已优先搜索 paper_agent_files、Downloads 和 Desktop "
                "里的同名或近似同名 PDF；如果浏览器能下载，把 PDF 放在这些目录后再次点击生成即可自动复用。"
            )
        raise gr.Error(f"论文链接下载失败：{exc}。{retry_hint}{proxy_hint}") from exc


def _try_local_pdf_download(url: str, save_path: Path, size_limit: int | None) -> str | None:
    filename = _download_filename_from_url(url)
    candidate = _find_local_pdf_candidate(filename, save_path)
    if candidate is None:
        return None
    if size_limit and candidate.stat().st_size > size_limit:
        raise gr.Error("文件超过大小限制，请下载后使用文件上传。")
    save_path.mkdir(parents=True, exist_ok=True)
    target = save_path / filename
    try:
        if candidate.resolve() == target.resolve():
            logger.info("Using existing local PDF for download URL: %s", candidate)
            return str(candidate)
    except OSError:
        pass
    shutil.copy2(candidate, target)
    logger.info("Reusing local PDF %s for download URL.", candidate)
    return str(target)


def _find_local_pdf_candidate(filename: str, save_path: Path) -> Path | None:
    search_dirs = _local_pdf_search_dirs(save_path)
    for directory in search_dirs:
        candidate = directory / filename
        if _usable_local_pdf(candidate):
            return candidate
    expected_stem = Path(filename).stem.lower()
    expected_base = re.sub(r"v\d+$", "", expected_stem)
    for directory in search_dirs:
        if not directory.exists() or not directory.is_dir():
            continue
        try:
            matches = sorted(directory.glob(filename))
        except OSError:
            continue
        for candidate in matches:
            if _usable_local_pdf(candidate):
                return candidate
        try:
            versioned_matches = sorted(directory.glob(f"{expected_base}*.pdf"))
        except OSError:
            continue
        for candidate in versioned_matches:
            if not _usable_local_pdf(candidate):
                continue
            candidate_base = re.sub(r"v\d+$", "", candidate.stem.lower())
            if candidate_base == expected_base:
                return candidate
    expected_tokens = _filename_match_tokens(filename)
    if not expected_tokens:
        return None
    for directory in search_dirs:
        if not directory.exists() or not directory.is_dir():
            continue
        try:
            candidates = sorted(directory.glob("*.pdf"), key=lambda item: item.stat().st_mtime, reverse=True)
        except OSError:
            continue
        for candidate in candidates[:80]:
            if not _usable_local_pdf(candidate):
                continue
            candidate_tokens = _filename_match_tokens(candidate.name)
            if expected_tokens.issubset(candidate_tokens):
                return candidate
    return None


def _local_pdf_search_dirs(save_path: Path) -> list[Path]:
    dirs = [
        save_path,
        Path.cwd() / "paper_agent_files",
        Path.home() / "Downloads",
        Path.home() / "Desktop",
    ]
    result: list[Path] = []
    seen: set[str] = set()
    for directory in dirs:
        try:
            key = str(directory.resolve()).lower()
        except OSError:
            key = str(directory).lower()
        if key in seen:
            continue
        seen.add(key)
        result.append(directory)
    return result


def _usable_local_pdf(path: Path) -> bool:
    try:
        return path.is_file() and path.suffix.lower() == ".pdf" and path.stat().st_size > 0
    except OSError:
        return False


def _filename_match_tokens(filename: str) -> set[str]:
    stem = Path(filename).stem.lower()
    stem = re.sub(r"\(\d+\)$", "", stem).strip()
    tokens = {
        token
        for token in re.split(r"[^a-z0-9]+", stem)
        if len(token) >= 4 and token not in {"paper", "cvpr", "2026", "content"}
    }
    return tokens


def _looks_like_dns_failure(exc: BaseException) -> bool:
    text = repr(exc).lower()
    return any(
        marker in text
        for marker in (
            "nameresolutionerror",
            "failed to resolve",
            "getaddrinfo failed",
            "could not resolve host",
            "temporary failure in name resolution",
        )
    )


def _download_timeout() -> tuple[float, float]:
    return (
        _get_config_float(
            "PAPER_AGENT_DOWNLOAD_CONNECT_TIMEOUT", DOWNLOAD_CONNECT_TIMEOUT
        ),
        _get_config_float("PAPER_AGENT_DOWNLOAD_READ_TIMEOUT", DOWNLOAD_READ_TIMEOUT),
    )


def _get_config_int(key: str, default: int) -> int:
    try:
        return max(1, int(get_config_or_env(key, str(default))))
    except (TypeError, ValueError):
        return default


def _get_config_float(key: str, default: float) -> float:
    value = get_config_or_env(key)
    if not value:
        return default
    try:
        parsed = float(value)
    except ValueError:
        return default
    return parsed if parsed > 0 else default


def _download_proxy_config() -> str:
    values = [
        get_config_or_env("PAPER_AGENT_DOWNLOAD_PROXIES"),
        get_config_or_env("PAPER_AGENT_DOWNLOAD_PROXY"),
    ]
    return " ".join(value for value in values if value)


def _request_download_candidates(
    url: str, default_trust_env: bool, configured_proxy: str
) -> list[tuple[str, str | None, bool]]:
    if get_config_bool_or_env("PAPER_AGENT_DOWNLOAD_NO_PROXY"):
        return [("noproxy", None, False)]

    candidates: list[tuple[str, str | None, bool]] = []
    seen: set[tuple[str, str]] = set()

    def add(mode: str, proxy: str | None, trust_env: bool) -> None:
        key = ("env" if trust_env else proxy or "", mode)
        if key in seen:
            return
        seen.add(key)
        candidates.append((mode, proxy, trust_env))

    for mode, proxy in _configured_proxy_candidates(configured_proxy):
        add(mode, proxy, False)
    for name in (
        "HTTPS_PROXY",
        "https_proxy",
        "HTTP_PROXY",
        "http_proxy",
        "ALL_PROXY",
        "all_proxy",
    ):
        value = os.environ.get(name)
        for mode, proxy in _configured_proxy_candidates(value or "", f"env-{name}"):
            add(mode, proxy, False)
    system_proxy = _windows_system_proxy()
    for mode, proxy in _configured_proxy_candidates(system_proxy, "windows-system-proxy"):
        add(mode, proxy, False)
    add("requests-default", None, default_trust_env)
    if default_trust_env:
        add("noproxy", None, False)
    return candidates


def _set_session_proxy(session: requests.Session, proxy: str) -> None:
    try:
        session.proxies.update({"http": proxy, "https": proxy})
    except AttributeError:
        logger.debug("Session object has no proxies attribute; skipping proxy setup.")


def _configured_proxy_candidates(raw_value: str, label: str = "configured-proxy") -> list[tuple[str, str]]:
    proxies = _split_proxy_config(raw_value)
    candidates: list[tuple[str, str]] = []
    seen: set[str] = set()
    for index, proxy in enumerate(proxies, 1):
        for variant_label, variant in _proxy_protocol_variants(proxy):
            normalized = variant.strip().lower()
            if not normalized or normalized in seen:
                continue
            seen.add(normalized)
            suffix = f"-{index}" if len(proxies) > 1 else ""
            candidates.append((f"{label}{suffix}-{variant_label}", variant))
    return candidates


def _split_proxy_config(raw_value: str) -> list[str]:
    result: list[str] = []
    for item in re.split(r"[\s,;]+", raw_value or ""):
        proxy = item.strip()
        if proxy:
            result.append(proxy)
    return result


def _proxy_protocol_variants(proxy: str) -> list[tuple[str, str]]:
    proxy = proxy.strip()
    if not proxy:
        return []
    parsed = urlparse(proxy if "://" in proxy else f"http://{proxy}")
    if not parsed.netloc:
        return [("as-is", proxy)]
    original = proxy if "://" in proxy else f"http://{proxy}"
    variants = [("as-is", original)]
    if get_config_bool_or_env("PAPER_AGENT_DOWNLOAD_EXPAND_PROXY_VARIANTS", True):
        for scheme in ("http", "https", "socks5h", "socks5"):
            variants.append((scheme, parsed._replace(scheme=scheme).geturl()))
    return variants


def _try_curl_download(
    url: str,
    save_path: Path,
    size_limit: int | None,
    download_proxy: str,
    progress_callback: DownloadProgressCallback | None,
) -> str | None:
    if get_config_bool_or_env("PAPER_AGENT_DISABLE_CURL_DOWNLOAD"):
        return None
    curl = shutil.which("curl.exe") or shutil.which("curl")
    if not curl:
        return None

    filename = _download_filename_from_url(url)
    target = save_path / filename
    temp_target = target.with_name(f"{target.name}.part")
    temp_target.unlink(missing_ok=True)

    command = [
        curl,
        "-L",
        "--fail",
        "--silent",
        "--show-error",
        "--http1.1",
        "--speed-limit",
        get_config_or_env("PAPER_AGENT_CURL_SPEED_LIMIT", "32768"),
        "--speed-time",
        get_config_or_env("PAPER_AGENT_CURL_SPEED_TIME", "15"),
        "--connect-timeout",
        get_config_or_env("PAPER_AGENT_CURL_CONNECT_TIMEOUT", "20"),
        "--max-time",
        get_config_or_env("PAPER_AGENT_CURL_MAX_TIME", "180"),
        "-A",
        DOWNLOAD_HEADERS["User-Agent"],
        "-o",
        str(temp_target),
        url,
    ]

    for mode, proxy in _curl_proxy_candidates(download_proxy):
        temp_target.unlink(missing_ok=True)
        attempt_command = list(command)
        if proxy:
            attempt_command[1:1] = ["--proxy", proxy]
        elif mode == "noproxy":
            attempt_command[1:1] = ["--noproxy", "*"]

        try:
            logger.info("Downloading paper with curl (%s).", mode)
            process = subprocess.Popen(
                attempt_command,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
                text=True,
                encoding="utf-8",
                errors="replace",
            )
            while process.poll() is None:
                if progress_callback and temp_target.exists():
                    progress_callback(temp_target.stat().st_size, None)
                time.sleep(0.2)
            stderr = process.stderr.read() if process.stderr else ""
        except OSError as exc:
            logger.debug("curl download failed to start, falling back: %s", exc)
            temp_target.unlink(missing_ok=True)
            return None

        if process.returncode == 0:
            break
        logger.debug(
            "curl download failed with code %s in %s mode: %s",
            process.returncode,
            mode,
            stderr.strip(),
        )
    else:
        temp_target.unlink(missing_ok=True)
        return None

    if not temp_target.exists() or temp_target.stat().st_size <= 0:
        temp_target.unlink(missing_ok=True)
        return None
    if size_limit and temp_target.stat().st_size > size_limit:
        temp_target.unlink(missing_ok=True)
        raise gr.Error("文件超过大小限制，请下载后使用文件上传。")

    if progress_callback:
        progress_callback(temp_target.stat().st_size, temp_target.stat().st_size)
    temp_target.replace(target)
    return str(target)


def _curl_proxy_candidates(configured_proxy: str) -> list[tuple[str, str | None]]:
    if get_config_bool_or_env("PAPER_AGENT_DOWNLOAD_NO_PROXY"):
        return [("noproxy", None)]

    candidates: list[tuple[str, str | None]] = []
    seen_modes: set[str] = set()
    seen_proxies: set[str] = set()

    def add(mode: str, proxy: str | None) -> None:
        normalized_proxy = (proxy or "").strip().lower()
        if normalized_proxy:
            if normalized_proxy in seen_proxies:
                return
            seen_proxies.add(normalized_proxy)
        elif mode in seen_modes:
            return
        candidates.append((mode, proxy))
        seen_modes.add(mode)

    for mode, proxy in _configured_proxy_candidates(configured_proxy):
        add(mode, proxy)
    for name in (
        "HTTPS_PROXY",
        "https_proxy",
        "HTTP_PROXY",
        "http_proxy",
        "ALL_PROXY",
        "all_proxy",
    ):
        value = os.environ.get(name)
        for mode, proxy in _configured_proxy_candidates(value or "", f"env-{name}"):
            add(mode, proxy)
    system_proxy = _windows_system_proxy()
    for mode, proxy in _configured_proxy_candidates(system_proxy, "windows-system-proxy"):
        add(mode, proxy)

    add("curl-default", None)
    return candidates


def _windows_system_proxy() -> str:
    if os.name != "nt":
        return ""
    try:
        import winreg

        with winreg.OpenKey(
            winreg.HKEY_CURRENT_USER,
            r"Software\Microsoft\Windows\CurrentVersion\Internet Settings",
        ) as key:
            proxy_enabled, _ = winreg.QueryValueEx(key, "ProxyEnable")
            if not proxy_enabled:
                return ""
            proxy_server, _ = winreg.QueryValueEx(key, "ProxyServer")
    except OSError:
        return ""

    proxy = str(proxy_server or "").strip()
    if not proxy:
        return ""
    if ";" in proxy:
        entries = {}
        for item in proxy.split(";"):
            if "=" not in item:
                continue
            scheme, value = item.split("=", 1)
            entries[scheme.strip().lower()] = value.strip()
        proxy = (
            entries.get("https")
            or entries.get("http")
            or next(iter(entries.values()), "")
        )
    if proxy and "://" not in proxy:
        proxy = f"http://{proxy}"
    return proxy


def _try_parallel_range_download(
    url: str,
    save_path: Path,
    size_limit: int | None,
    trust_env: bool,
    download_proxy: str,
    progress_callback: DownloadProgressCallback | None,
) -> str | None:
    if get_config_bool_or_env("PAPER_AGENT_DISABLE_PARALLEL_DOWNLOAD"):
        return None

    head = None
    selected_mode = ""
    selected_proxy: str | None = None
    selected_trust_env = trust_env
    for mode, proxy, candidate_trust_env in _request_download_candidates(url, trust_env, download_proxy):
        head_session = requests.Session()
        head_session.trust_env = candidate_trust_env
        if proxy:
            _set_session_proxy(head_session, proxy)
        try:
            candidate_head = head_session.head(
                url,
                allow_redirects=True,
                timeout=(6, 20),
                headers=DOWNLOAD_HEADERS,
            )
            candidate_head.raise_for_status()
        except (AttributeError, requests.exceptions.RequestException) as exc:
            logger.debug("Parallel download HEAD failed in %s mode, falling back: %s", mode, exc)
            continue
        accept_ranges = (candidate_head.headers.get("Accept-Ranges") or "").lower()
        content_length = candidate_head.headers.get("Content-Length")
        if (
            "bytes" not in accept_ranges
            or not content_length
            or not content_length.isdigit()
        ):
            logger.debug("Parallel download skipped in %s mode: server did not advertise byte ranges.", mode)
            continue
        head = candidate_head
        selected_mode = mode
        selected_proxy = proxy
        selected_trust_env = candidate_trust_env
        break

    if head is None:
        return None

    content_length = head.headers.get("Content-Length") or "0"
    total_size = int(content_length)
    if total_size <= PARALLEL_DOWNLOAD_CHUNK_SIZE:
        return None
    if size_limit and total_size > size_limit:
        raise gr.Error("文件超过大小限制，请下载后使用文件上传。")

    target = save_path / _download_filename(url, head)
    temp_target = target.with_name(f"{target.name}.part")
    part_dir = target.with_name(f"{target.name}.parts")
    part_dir.mkdir(parents=True, exist_ok=True)

    ranges: list[tuple[int, int, Path]] = []
    part_size = (
        total_size + PARALLEL_DOWNLOAD_WORKERS - 1
    ) // PARALLEL_DOWNLOAD_WORKERS
    for index, start in enumerate(range(0, total_size, part_size)):
        end = min(start + part_size - 1, total_size - 1)
        ranges.append((start, end, part_dir / f"part-{index:02d}"))

    downloaded = 0
    lock = threading.Lock()

    def report(delta: int) -> None:
        nonlocal downloaded
        with lock:
            downloaded += delta
            current = downloaded
        if progress_callback:
            progress_callback(current, total_size)

    def download_range(start: int, end: int, part_path: Path) -> None:
        session = requests.Session()
        session.trust_env = selected_trust_env
        if selected_proxy:
            _set_session_proxy(session, selected_proxy)
        headers = dict(DOWNLOAD_HEADERS)
        headers["Range"] = f"bytes={start}-{end}"
        with session.get(
            url, stream=True, timeout=(8, 60), headers=headers
        ) as response:
            response.raise_for_status()
            if response.status_code != 206:
                raise requests.exceptions.RequestException(
                    f"range request returned {response.status_code}"
                )
            written = 0
            with open(part_path, "wb") as file:
                for chunk in response.iter_content(
                    chunk_size=PARALLEL_DOWNLOAD_CHUNK_SIZE
                ):
                    if not chunk:
                        continue
                    file.write(chunk)
                    written += len(chunk)
                    report(len(chunk))
            expected = end - start + 1
            if written != expected:
                raise requests.exceptions.ChunkedEncodingError(
                    f"incomplete range {start}-{end}: {written} bytes read, {expected} expected"
                )

    try:
        if progress_callback:
            progress_callback(0, total_size)
        logger.info("Downloading paper with parallel range requests (%s).", selected_mode)
        with ThreadPoolExecutor(
            max_workers=min(PARALLEL_DOWNLOAD_WORKERS, len(ranges))
        ) as executor:
            futures = [
                executor.submit(download_range, start, end, part_path)
                for start, end, part_path in ranges
            ]
            for future in as_completed(futures):
                future.result()

        with open(temp_target, "wb") as output:
            for _, _, part_path in ranges:
                with open(part_path, "rb") as part:
                    shutil.copyfileobj(part, output)
        if temp_target.stat().st_size != total_size:
            raise requests.exceptions.ChunkedEncodingError(
                f"incomplete merged download: {temp_target.stat().st_size} bytes read, {total_size} expected"
            )
        temp_target.replace(target)
        shutil.rmtree(part_dir, ignore_errors=True)
        return str(target)
    except (OSError, requests.exceptions.RequestException) as exc:
        logger.debug("Parallel download failed, falling back: %s", exc)
        temp_target.unlink(missing_ok=True)
        shutil.rmtree(part_dir, ignore_errors=True)
        return None


def _download_should_trust_env(url: str) -> bool:
    if get_config_bool_or_env("PAPER_AGENT_DOWNLOAD_NO_PROXY"):
        return False
    if get_config_bool_or_env("PAPER_AGENT_DOWNLOAD_USE_ENV_PROXY"):
        return True
    if _download_proxy_config():
        return False
    host = urlparse(url).netloc.lower()
    if host.endswith("arxiv.org"):
        return False
    return True


def _normalize_paper_url(url: str) -> str:
    normalized = url.strip()
    parsed = urlparse(normalized)
    if parsed.netloc.lower().endswith("arxiv.org") and parsed.path.startswith("/abs/"):
        paper_id = parsed.path.removeprefix("/abs/").strip("/")
        if paper_id:
            return f"https://arxiv.org/pdf/{paper_id}"
    return normalized


def _validate_paper_url(value: str) -> str:
    normalized = _normalize_paper_url(str(value or ""))
    parsed = urlparse(normalized)
    if parsed.scheme.lower() not in {"http", "https"} or not parsed.netloc:
        raise gr.Error(INVALID_PAPER_URL_MESSAGE)
    return normalized


def _download_filename_from_url(url: str) -> str:
    filename = os.path.basename(unquote(urlparse(url).path)).strip() or "paper"
    if not filename.lower().endswith(".pdf"):
        filename = f"{filename}.pdf"
    return filename


def _download_filename(url: str, response: requests.Response) -> str:
    content = response.headers.get("Content-Disposition")
    try:
        _, params = cgi.parse_header(content)
        filename = params["filename"]
    except Exception:
        filename = Path(unquote(urlparse(url).path)).name or "paper"
    return os.path.splitext(os.path.basename(filename))[0] + ".pdf"


def _download_expected_size(
    response: requests.Response, resume_from: int
) -> int | None:
    content_range = response.headers.get("Content-Range", "")
    if "/" in content_range:
        total = content_range.rsplit("/", 1)[-1].strip()
        if total.isdigit():
            return int(total)
    content_length = response.headers.get("Content-Length")
    if content_length and content_length.isdigit():
        length = int(content_length)
        return resume_from + length if response.status_code == 206 else length
    return None


def _queue_detail(value: object) -> str:
    text = str(value or "").replace("`", "'").replace("\n", " ").strip()
    return text[:220]


def _gradio_file_url(value: object) -> str:
    path = Path(str(value or ""))
    if not path.is_file():
        return ""
    return f"/gradio_api/file={quote(path.resolve().as_posix(), safe='/:')}"


class PaperQueue:
    """Download -> summary pipeline for a batch of paper URLs."""

    ACTIVE_STATUSES = {"pending", "downloading", "downloaded", "summarizing"}

    def __init__(
        self,
        download_workers: int | None = None,
        summary_workers: int | None = None,
    ) -> None:
        self.items: list[dict[str, object]] = []
        self._lock = threading.RLock()
        self._download_tasks: queue_lib.Queue[str] = queue_lib.Queue()
        self._summary_tasks: queue_lib.Queue[str] = queue_lib.Queue()
        self._result_queue: queue_lib.Queue[dict[str, object]] = queue_lib.Queue()
        self._stop = threading.Event()
        self._item_cancel: dict[str, threading.Event] = {}
        self._download_pending: set[str] = set()
        self._threads: list[tuple[int, threading.Thread]] = []
        self._generation = 0
        self.options: dict[str, object] = {}
        self._running = False
        self.download_workers = max(1, int(download_workers or _get_config_int("PAPER_QUEUE_DOWNLOAD_WORKERS", 4)))
        self.summary_workers = max(1, int(summary_workers or _get_config_int("PAPER_QUEUE_SUMMARY_WORKERS", 1)))
        self.downloader = self._download_one
        self.summarizer = self._summarize_one

    def enqueue(self, values: object) -> tuple[list[str], list[str]]:
        entries = str(values).splitlines() if isinstance(values, str) else list(values or [])
        accepted: list[str] = []
        rejected: list[str] = []
        for raw in entries:
            value = str(raw).strip()
            if not value:
                continue
            try:
                url = _validate_paper_url(value)
            except gr.Error as exc:
                rejected.append(f"{value}：{exc}")
                continue
            with self._lock:
                duplicate = next(
                    (
                        item
                        for item in self.items
                        if item["url"] == url and item["status"] in self.ACTIVE_STATUSES
                    ),
                    None,
                )
                if duplicate is not None:
                    rejected.append(f"{url}：已在队列中")
                    continue
                index = len(self.items) + 1
                stem = Path(_download_filename_from_url(url)).stem
                stem = re.sub(r"[^A-Za-z0-9_.-]+", "_", stem) or "paper"
                item = {
                    "id": uuid.uuid4().hex,
                    "url": url,
                    "name": f"{index:02d}-{stem}",
                    "status": "pending",
                    "detail": "等待下载",
                    "pdf": "",
                    "docx": "",
                }
                self.items.append(item)
                self._item_cancel[str(item["id"])] = threading.Event()
            accepted.append(url)
        return accepted, rejected

    def has_active(self, url: str) -> bool:
        normalized = _validate_paper_url(url)
        with self._lock:
            return any(
                item["url"] == normalized and item["status"] in self.ACTIVE_STATUSES
                for item in self.items
            )

    def start(self, options: dict[str, object]) -> bool:
        """Start workers if needed and dispatch any newly queued links.

        Workers stay alive between submissions so a link added while another
        paper is being processed is picked up by the existing pipeline.
        """
        with self._lock:
            self.options = dict(options)
            active_threads = [
                thread
                for generation, thread in self._threads
                if generation == self._generation and thread.is_alive()
            ]
            pending = [
                item
                for item in self.items
                if item["status"] == "pending"
                and str(item["id"]) not in self._download_pending
            ]
            if not pending and active_threads:
                return False
            if not active_threads:
                self._stop.clear()
                self._generation += 1
                generation = self._generation
                workers = [
                    threading.Thread(
                        target=self._download_loop,
                        args=(generation,),
                        daemon=True,
                        name="paper-queue-download",
                    )
                    for _ in range(self.download_workers)
                ]
                workers.extend(
                    threading.Thread(
                        target=self._summary_loop,
                        args=(generation,),
                        daemon=True,
                        name="paper-queue-summary",
                    )
                    for _ in range(self.summary_workers)
                )
                self._threads = [(generation, thread) for thread in workers]
                self._running = True
                for thread in workers:
                    thread.start()
            active_ids = {
                str(item["id"])
                for item in self.items
                if item["status"] in {"pending", "downloading", "downloaded", "summarizing"}
            }
            for item_id in active_ids:
                self._item_cancel.setdefault(item_id, threading.Event())
            for item in pending:
                item_id = str(item["id"])
                self._download_pending.add(item_id)
                self._download_tasks.put(item_id)
            return bool(pending)

    def stop(self) -> None:
        self._stop.set()
        with self._lock:
            events = list(self._item_cancel.values())
            self._download_pending.clear()
            while not self._download_tasks.empty():
                self._download_tasks.get_nowait()
            while not self._summary_tasks.empty():
                self._summary_tasks.get_nowait()
            while not self._result_queue.empty():
                self._result_queue.get_nowait()
            for item in self.items:
                if item["status"] in {"pending", "downloading", "downloaded", "summarizing"}:
                    item["status"] = "cancelled"
                    item["detail"] = "已停止"
            self._generation += 1
            self._running = False
        for event in events:
            event.set()

    def clear(self) -> bool:
        with self._lock:
            if self._pipeline_busy():
                return False
            self.items.clear()
            self._item_cancel.clear()
            self._download_pending.clear()
            while not self._download_tasks.empty():
                self._download_tasks.get_nowait()
            while not self._summary_tasks.empty():
                self._summary_tasks.get_nowait()
            while not self._result_queue.empty():
                self._result_queue.get_nowait()
            return True

    def _pipeline_busy(self) -> bool:
        with self._lock:
            active = any(
                item["status"] in {"pending", "downloading", "downloaded", "summarizing"}
                for item in self.items
            )
            return (
                active
                or bool(self._download_pending)
                or not self._download_tasks.empty()
                or not self._summary_tasks.empty()
            )

    def wait(self, timeout: float | None = None) -> bool:
        deadline = None if timeout is None else time.monotonic() + timeout
        while self._pipeline_busy():
            if deadline is not None and time.monotonic() >= deadline:
                return False
            time.sleep(0.05)
        return True

    def success_files(self) -> list[str]:
        with self._lock:
            paths = [str(item["docx"]) for item in self.items if item["status"] == "success" and item["docx"]]
        return [path for path in paths if Path(path).exists()]

    def take_result(self) -> dict[str, object] | None:
        """Return one freshly finished item so the GUI can restore its result view."""
        try:
            return self._result_queue.get_nowait()
        except queue_lib.Empty:
            return None

    def _publish_result(self, item: dict[str, object], result: SummaryRunResult) -> None:
        with self._lock:
            item["result"] = result
            self._result_queue.put(
                {
                    "result": result,
                    "pdf": str(item.get("pdf") or ""),
                }
            )

    def render(self) -> str:
        with self._lock:
            items = [dict(item) for item in self.items]
        counts = {
            "success": sum(item["status"] == "success" for item in items),
            "failed": sum(item["status"] == "failed" for item in items),
            "active": sum(
                item["status"] in {"downloading", "downloaded", "summarizing"} for item in items
            ),
            "waiting": sum(item["status"] == "pending" for item in items),
            "cancelled": sum(item["status"] == "cancelled" for item in items),
        }
        lines = [
            "**队列状态**："
            f"成功 {counts['success']}，失败 {counts['failed']}，"
            f"进行中 {counts['active']}，等待 {counts['waiting']}，已停止 {counts['cancelled']}。"
        ]
        sections = (
            ("生成成功", {"success"}),
            ("生成失败", {"failed"}),
            ("进行中", {"downloading", "downloaded", "summarizing"}),
            ("等待中", {"pending"}),
            ("已停止", {"cancelled"}),
        )
        for title, statuses in sections:
            rows = [item for item in items if item["status"] in statuses]
            if not rows:
                continue
            lines.append(f"\n**{title}（{len(rows)}）**")
            for item in rows:
                name = _queue_detail(item["name"])
                artifact_links: list[str] = []
                if item["status"] == "success":
                    docx_url = _gradio_file_url(item["docx"])
                    pdf_url = _gradio_file_url(item["pdf"])
                    if docx_url:
                        artifact_links.append(f"[下载 Word]({docx_url})")
                        name = f"[{name}]({docx_url})"
                    if pdf_url:
                        artifact_links.append(f"[预览 PDF]({pdf_url})")
                artifact = (
                    " / ".join(artifact_links)
                    if artifact_links
                    else _queue_detail(item["docx"] or item["pdf"] or item["url"])
                )
                lines.append(
                    f"- {name}：{artifact} — {_queue_detail(item['detail'])}"
                )
        return "\n".join(lines)

    def _set_item(self, item: dict[str, object], status: str, detail: str, **fields: object) -> None:
        with self._lock:
            if self._stop.is_set() and item["status"] == "cancelled":
                return
            item["status"] = status
            item["detail"] = detail
            for key, value in fields.items():
                item[key] = value

    def _find_item(self, item_id: str) -> dict[str, object] | None:
        with self._lock:
            return next((item for item in self.items if item["id"] == item_id), None)

    def _options_snapshot(self) -> dict[str, object]:
        with self._lock:
            return dict(self.options)

    def _download_loop(self, generation: int) -> None:
        while not self._stop.is_set() and generation == self._generation:
            try:
                item_id = self._download_tasks.get(timeout=0.2)
            except queue_lib.Empty:
                continue
            try:
                with self._lock:
                    self._download_pending.discard(item_id)
                item = self._find_item(item_id)
                if item is None or item["status"] != "pending":
                    continue
                self._set_item(item, "downloading", "正在下载")
                options = self._options_snapshot()
                try:
                    path = self.downloader(item, options)
                    if self._stop.is_set() or generation != self._generation:
                        continue
                    self._set_item(item, "downloaded", "等待翻译", pdf=str(path))
                    self._summary_tasks.put(item_id)
                except Exception as exc:
                    if self._stop.is_set() or generation != self._generation:
                        continue
                    logger.exception("Queued paper download failed for %s", item["url"])
                    reason_code = "network_timeout" if is_recoverable_error(exc) else "download_failure"
                    failure = SummaryRunResult(
                        status="timeout" if reason_code == "network_timeout" else "failed",
                        message=str(exc),
                        current_stage="Download",
                        reason_codes=[reason_code],
                        downloadable=False,
                    )
                    self._set_item(item, "failed", f"下载失败：{exc}")
                    self._publish_result(item, failure)
            finally:
                self._download_tasks.task_done()

    def _summary_loop(self, generation: int) -> None:
        active_statuses = {"downloading", "downloaded", "summarizing"}
        while not self._stop.is_set() and generation == self._generation:
            try:
                item_id = self._summary_tasks.get(timeout=0.2)
            except queue_lib.Empty:
                continue
            try:
                item = self._find_item(item_id)
                if (
                    item is None
                    or item["status"] not in active_statuses
                    or self._stop.is_set()
                    or generation != self._generation
                ):
                    continue
                self._set_item(item, "summarizing", "正在翻译")
                options = self._options_snapshot()
                try:
                    result = self.summarizer(item, options)
                    if self._stop.is_set() or generation != self._generation:
                        continue
                    if (
                        result is not None
                        and result.status in {"success", "warning"}
                        and result.downloadable
                        and result.docx_path
                    ):
                        self._set_item(
                            item,
                            "success",
                            "生成成功",
                            docx=str(result.docx_path),
                        )
                        self._publish_result(item, result)
                    else:
                        message = getattr(result, "message", "未知错误") if result is not None else "未知错误"
                        failure = result or SummaryRunResult(
                            status="failed",
                            message=message,
                            current_stage="Workflow",
                            downloadable=False,
                        )
                        self._set_item(item, "failed", f"生成失败：{message}")
                        self._publish_result(item, failure)
                except CancelledError:
                    if self._stop.is_set() or generation != self._generation:
                        continue
                    self._set_item(item, "cancelled", "已停止")
                except Exception as exc:
                    if self._stop.is_set() or generation != self._generation:
                        continue
                    logger.exception("Queued paper summary failed for %s", item["url"])
                    failure = SummaryRunResult(
                        status="failed",
                        message=f"{type(exc).__name__}: {exc}",
                        current_stage="Workflow",
                        reason_codes=["workflow_failure"],
                        downloadable=False,
                    )
                    self._set_item(item, "failed", f"生成失败：{exc}")
                    self._publish_result(item, failure)
            finally:
                self._summary_tasks.task_done()

    def _download_one(self, item: dict[str, object], options: dict[str, object]) -> Path:
        target = Path("paper_agent_files") / "queue-downloads" / str(item["name"])
        target.mkdir(parents=True, exist_ok=True)
        last_update = 0.0

        def progress(downloaded: int, total: int | None) -> None:
            nonlocal last_update
            now = time.monotonic()
            if now - last_update < 0.5:
                return
            last_update = now
            if total:
                detail = (
                    f"正在下载 {downloaded / 1024 / 1024:.1f}/"
                    f"{total / 1024 / 1024:.1f} MB"
                )
            else:
                detail = f"正在下载 {downloaded / 1024 / 1024:.1f} MB"
            with self._lock:
                if item["status"] == "downloading":
                    item["detail"] = detail

        return download_with_limit(
            str(item["url"]),
            target,
            None,
            progress_callback=progress,
            timeout=(10, 30),
        )

    def _summarize_one(self, item: dict[str, object], options: dict[str, object]) -> SummaryRunResult:
        return summarize_paper_detailed(
            Path(str(item["pdf"])),
            Path("paper_agent_files"),
            pages=options.get("pages"),
            summary_language="中文",
            codex_envs=dict(options.get("codex_envs") or {}),
            max_assets=int(options.get("max_assets") or DEFAULT_MAX_ASSETS),
            paper_url=str(item["url"]),
            progress=None,
            cancellation_event=self._item_cancel.get(str(item["id"])),
        )


_paper_queues: dict[str, PaperQueue] = {}
_paper_queues_lock = threading.RLock()
_queue_render_cache: dict[str, str] = {}


def _paper_queue_for(session_id: object) -> PaperQueue:
    key = str(session_id or "default")
    with _paper_queues_lock:
        return _paper_queues.setdefault(key, PaperQueue())


def _cancel_summary_session(session_id) -> bool:
    if session_id is None:
        return False
    with cancellation_event_lock:
        event = cancellation_event_map.pop(session_id, None)
    if event is None or event.is_set():
        return False
    logger.info("Stopping summary for session %s", session_id)
    event.set()
    return True


def _start_summary_session(state: dict) -> tuple[uuid.UUID, threading.Event]:
    _cancel_summary_session(state.get("session_id"))
    session_id = uuid.uuid4()
    cancellation_event = threading.Event()
    with cancellation_event_lock:
        cancellation_event_map[session_id] = cancellation_event
    state["session_id"] = session_id
    return session_id, cancellation_event


def stop_summary_file(state: dict, queue_session: str | None = None) -> str | None:
    """Stop the active single summary and the URL queue when linked."""
    session_id = state.get("session_id")
    if session_id is not None:
        _cancel_summary_session(session_id)
        state["session_id"] = None
    return queue_stop(queue_session) if queue_session else None


def _format_summary_diagnostics(result: SummaryRunResult) -> str:
    if result.status == "success":
        return "Word 文档已生成，并通过内容与渲染检查。"
    if result.status == "warning":
        if any(code.startswith("renderer_") for code in result.reason_codes):
            return "Word 文档已生成，内容与图表结构检查通过；本机 Word/LibreOffice 渲染服务不可用，因此未完成自动分页预览。"
        return "Word 文档已生成。排版检查发现轻微问题，但不影响下载和阅读。"

    issue, cause = _summary_failure_explanation(result)
    return f"**问题：** {issue}\n\n**失败原因：** {cause}"


def _summary_failure_explanation(result: SummaryRunResult) -> tuple[str, str]:
    message = str(result.message or "").strip()
    lowered = message.lower()
    rejection_code = next(
        (code for code in result.reason_codes if code in {"model_request_blocked", "model_access_denied"}),
        "",
    ) or model_request_rejection_code(RuntimeError(message))
    if rejection_code:
        request_match = re.search(r"request id:\s*([A-Za-z0-9_-]+)", message, re.I)
        request_hint = f" 请求 ID：{request_match.group(1)}。" if request_match else ""
        issue = "模型接口拒绝访问。"
        if rejection_code == "model_request_blocked":
            issue = "模型网关预检拒绝了请求（HTTP 403）。" if "http 403" in lowered else "模型网关拒绝了请求。"
        cause = (
            "这不是网络超时，也不是 Word 最终检查失败。"
            "请让当前 CODEX_BASE_URL 的接口管理员核查访问权限及预检拒绝原因；"
            "程序不会自动重试或切换接口绕过拒绝。" + request_hint
        )
        return issue, cause
    if "gateway_concurrency_limit" in result.reason_codes:
        return (
            "模型网关的账户并发额度已满。",
            "串行请求仍被限流。等当前模型请求结束后可重新生成，程序会复用已保存的分段笔记。",
        )
    if "gateway_queue_full" in result.reason_codes:
        return (
            "模型网关的服务队列已满。",
            "网关暂时无法接收生成请求。稍后重新生成时可复用已保存的分段笔记。",
        )
    if "model_output_limit" in result.reason_codes:
        return (
            "模型生成达到输出长度上限。",
            "接口在内容完成前截断了输出。重新生成时可以复用已保存的分段笔记。",
        )
    if "model_stream_failure" in result.reason_codes or "an error occurred during streaming" in lowered:
        request_match = re.search(r"request id:\s*([A-Za-z0-9_-]+)", message, re.I)
        request_hint = f" 请求 ID：{request_match.group(1)}。" if request_match else ""
        return (
            "模型服务的流式响应未完成。",
            "模型接口返回错误或提前关闭连接，未收到完整内容。可以重新生成，已完成的中间结果可用于恢复。" + request_hint,
        )
    asset_ids = list(dict.fromkeys(re.findall(r"\basset\s+(\d+)\b", lowered)))
    if len(asset_ids) == 1:
        asset_name = f"第 {asset_ids[0]} 个图表截图"
    elif asset_ids:
        asset_name = "资源 " + "、".join(f"Asset {asset_id}" for asset_id in asset_ids)
    else:
        asset_name = "论文内容"

    if "text-only" in lowered or "只有文字" in message or "图像主体" in message:
        issue = f"{asset_name}没有识别到有效的图像主体。"
        cause = "系统自动重新定位并复检后，仍无法确认截图完整，因此停止生成，避免把错误截图写入 Word。"
    elif "missing_asset_marker" in result.reason_codes or "missing screenshot marker" in lowered:
        label_match = re.search(r"(?:图|表|公式)\s*\d+", message)
        label = label_match.group(0).replace(" ", "") if label_match else "关键资源"
        issue = f"论文引用的{label}截图标记没有保留。"
        cause = "系统已找到对应资源，但最终报告中的占位符没有与资源清单对齐，因此停止生成，避免输出缺少证据的 Word。"
    elif (
        "missing critical asset" in lowered
        or "missing_critical_asset" in lowered
        or "missing_critical_asset" in result.reason_codes
    ):
        label_match = re.search(r"(?:图|表|公式)\s*\d+", message)
        label = label_match.group(0).replace(" ", "") if label_match else "关键图表"
        issue = f"论文引用的{label}没有成功提取。"
        cause = "系统尝试重新定位该图表后仍未得到完整截图，因此停止生成，避免输出缺少关键信息的 Word。"
    elif any(token in lowered for token in (
        "visual_contamination", "mixed_objects", "mixed_figure_table",
        "混入", "混合", "无关正文", "无关内容",
    )):
        issue = f"{asset_name}混入了其他图表或正文。"
        cause = "素材检查发现截图包含目标以外的内容，自动重裁后仍未通过，因此停止生成。"
    elif (
        "visual_crop_invalid" in result.reason_codes
        and "image_too_small" in result.reason_codes
    ):
        issue = f"{asset_name}存在边缘截断或分辨率不足。"
        cause = "RenderQA 检查到部分截图边缘不完整，或像素尺寸不足以保证 Word 中清晰阅读，已停止提供不可靠的文档。"
    elif "image_too_small" in result.reason_codes or "too small for a readable report" in lowered:
        issue = f"{asset_name}分辨率不足。"
        cause = "RenderQA 检查到截图像素尺寸不足以保证 Word 中清晰阅读，已停止提供不可靠的文档。"
    elif (
        "visual_crop_invalid" in result.reason_codes
        or "source bitmap is internally clipped" in lowered
        or "table bitmap contains meaningful content cut off" in lowered
        or "visual asset guard" in lowered
    ):
        issue = f"{asset_name}存在边缘截断。"
        cause = "截图完整性检查发现内容被截断，已停止提供不完整的 Word。"
    elif "table" in lowered and any(token in lowered for token in ("crop", "truncated", "body", "表格")):
        issue = f"{asset_name}不完整或混入了其他内容。"
        cause = "系统自动重裁并复检后仍未找到可靠的完整表格，因此停止生成。"
    elif "invalid_paper_url" in result.reason_codes:
        issue = "输入的内容不是有效的论文链接。"
        cause = "请粘贴以 http:// 或 https:// 开头的论文 PDF 链接；论文标题需要先在浏览器中打开对应 PDF 后再粘贴链接。"
    elif "model_configuration_error" in result.reason_codes or _is_model_configuration_error_message(message):
        issue = "模型配置不可用。"
        model_match = re.search(
            r"\b(?:gpt|dragon3api|claude|gemini|deepkey|cb|grok|glm)[A-Za-z0-9_.:/-]*",
            message,
            re.IGNORECASE,
        )
        model_hint = f"（当前配置：{model_match.group(0)}）" if model_match else ""
        cause = (
            f"当前 CODEX_BASE_URL 不支持配置的 CODEX_MODEL{model_hint}。"
            "请把 CODEX_MODEL 改成该接口 /models 列表中的完整模型名称后再重试。"
        )
    elif "model_connection_failure" in result.reason_codes or any(
        token in message for token in ("连接失败", "服务端断开", "网络链路")
    ):
        issue = "模型服务连接失败。"
        cause = "Codex 接口已自动重试，但服务端仍断开连接；请检查 CODEX_BASE_URL、CODEX_USE_PROXY/CODEX_PROXY 和接口服务状态后重试。"
    elif result.status == "timeout" or any(
        code in {"network_timeout", "verifier_transport_failure"} for code in result.reason_codes
    ):
        issue = "模型服务或下载连接超时。"
        cause = "自动重试后连接仍未恢复，本次任务无法继续。已有中间结果会保留供下次恢复。"
    else:
        issue = "论文总结未能通过最终检查。"
        cause = "系统自动修复和复检后仍存在会影响 Word 完整性的问题，因此没有提供不可靠的文档。"
    return issue, cause


def _is_model_configuration_error_message(message: str) -> bool:
    lowered = str(message or "").lower()
    return any(
        token in lowered
        for token in (
            "model_configuration_error",
            "unknown provider",
            "model_not_found",
            "model not found",
            "model does not exist",
        )
    )


def _summary_callback_response(result: SummaryRunResult, file_path: str | Path | None):
    preview_path = str(file_path) if file_path and str(file_path).lower().endswith(".pdf") else None
    download_path = str(result.docx_path) if result.downloadable and result.docx_path else None
    title = "## 论文总结已生成" if download_path else "## 生成失败"
    return (
        gr.update(value=download_path, visible=bool(download_path)),
        gr.update(value=preview_path, visible=bool(preview_path)),
        gr.update(value=title, visible=True),
        gr.update(visible=not bool(preview_path)),
        gr.update(value=_format_summary_diagnostics(result), visible=True),
        gr.update(value=None, visible=False),
    )


def _reset_summary_view(file_type: str):
    link_mode = file_type == "Link"
    return (
        gr.update(value=None, visible=False),
        gr.update(value=None, visible=False) if link_mode else gr.update(),
        gr.update(value="", visible=False),
        gr.update(visible=link_mode),
        gr.update(value="", visible=False),
        gr.update(value=None, visible=False),
    )


def _selected_pages(page_range: str, page_input: str) -> list[int] | None:
    if page_range != "Others":
        return page_map[page_range]
    selected: list[int] = []
    for page in str(page_input or "").split(","):
        page = page.strip()
        if not page:
            continue
        if "-" in page:
            start, end = page.split("-")
            selected.extend(range(int(start) - 1, int(end)))
        else:
            selected.append(int(page) - 1)
    return selected


def _queue_submit_response() -> tuple:
    """Keep the original single-paper view state untouched when a link is queued."""
    return tuple(gr.update() for _ in range(6))


def _submit_links_to_queue(
    link_input: str,
    page_range: str,
    page_input: str,
    max_assets: object,
    recaptcha_response: str,
    queue_session: str,
) -> tuple:
    if flag_demo and not verify_recaptcha(recaptcha_response):
        raise gr.Error("reCAPTCHA fail")
    raw_entries = [
        line.strip()
        for line in str(link_input or "").splitlines()
        if line.strip()
    ]
    if not raw_entries:
        raise gr.Error("No input")
    controller = _paper_queue_for(queue_session)
    new_urls: list[str] = []
    seen: set[str] = set()
    for raw in raw_entries:
        try:
            url = _validate_paper_url(raw)
        except gr.Error as exc:
            raise gr.Error(f"{raw}：{exc}") from exc
        if url in seen or controller.has_active(url):
            continue
        seen.add(url)
        new_urls.append(url)
    if not new_urls:
        return _queue_submit_response()
    _accepted, rejected = controller.enqueue(new_urls)
    if rejected:
        raise gr.Error("；".join(rejected))
    try:
        selected_page = _selected_pages(page_range, page_input)
        max_assets_value = int(max_assets)
    except (TypeError, ValueError):
        selected_page = None
        max_assets_value = DEFAULT_MAX_ASSETS
    controller.start(
        {
            "pages": selected_page,
            "max_assets": max_assets_value,
            "codex_envs": {
                "CODEX_BASE_URL": get_config_or_env("CODEX_BASE_URL"),
                "CODEX_API_KEY": get_config_or_env("CODEX_API_KEY"),
                "CODEX_MODEL": get_config_or_env("CODEX_MODEL"),
                "CODEX_USE_PROXY": get_config_or_env("CODEX_USE_PROXY"),
                "CODEX_PROXY": get_config_or_env("CODEX_PROXY"),
                "CODEX_WIRE_API": get_config_or_env("CODEX_WIRE_API"),
            },
        }
    )
    return _queue_submit_response()


def summarize_file(
    file_type,
    file_input,
    link_input,
    page_range,
    page_input,
    max_assets,
    recaptcha_response,
    state,
    queue_session: str | None = None,
    progress=gr.Progress(),
):
    if file_type != "File" and queue_session is not None:
        return _submit_links_to_queue(
            link_input,
            page_range,
            page_input,
            max_assets,
            recaptcha_response,
            queue_session,
        )
    session_id, cancellation_event = _start_summary_session(state)
    file_path = None
    summary_result: SummaryRunResult | None = None
    try:
        if flag_demo and not verify_recaptcha(recaptcha_response):
            raise gr.Error("reCAPTCHA fail")

        progress(0, desc="正在准备论文...")
        output = Path("paper_agent_files")
        output.mkdir(parents=True, exist_ok=True)

        if file_type == "File":
            if not file_input:
                raise gr.Error("No input")
            progress(0.03, desc="正在准备上传文件...")
            file_path = shutil.copy(file_input, output)
        else:
            if not link_input:
                raise gr.Error("No input")
            entered_paper_url = str(link_input).strip()
            paper_url = _validate_paper_url(entered_paper_url)
            progress(0.01, desc="正在下载论文...")

            def download_progress(downloaded: int, total: int | None) -> None:
                if cancellation_event.is_set():
                    raise CancelledError("task cancelled")
                if total:
                    ratio = min(downloaded / max(total, 1), 1.0)
                    downloaded_mb = downloaded / 1024 / 1024
                    total_mb = total / 1024 / 1024
                    progress(
                        0.01 + ratio * 0.09,
                        desc=f"正在下载论文... {downloaded_mb:.1f}/{total_mb:.1f} MB",
                    )
                else:
                    downloaded_mb = downloaded / 1024 / 1024
                    progress(0.03, desc=f"正在下载论文... {downloaded_mb:.1f} MB")

            file_path = download_with_limit(
                paper_url,
                output,
                5 * 1024 * 1024 if flag_demo else None,
                progress_callback=download_progress,
            )
            progress(0.1, desc="下载完成，正在解析论文...")

        if cancellation_event.is_set():
            raise CancelledError("task cancelled")

        selected_page = _selected_pages(page_range, page_input)

        try:
            max_assets_value = int(max_assets)
        except (TypeError, ValueError):
            max_assets_value = DEFAULT_MAX_ASSETS

        def progress_bar(value: float, desc: str):
            progress(value, desc=desc)

        summary_result = summarize_paper_detailed(
            file_path,
            output,
            pages=selected_page,
            summary_language="中文",
            codex_envs={
                "CODEX_BASE_URL": get_config_or_env("CODEX_BASE_URL"),
                "CODEX_API_KEY": get_config_or_env("CODEX_API_KEY"),
                "CODEX_MODEL": get_config_or_env("CODEX_MODEL"),
                "CODEX_USE_PROXY": get_config_or_env("CODEX_USE_PROXY"),
                "CODEX_PROXY": get_config_or_env("CODEX_PROXY"),
                "CODEX_WIRE_API": get_config_or_env("CODEX_WIRE_API"),
            },
            max_assets=max_assets_value,
            paper_url=entered_paper_url if file_type != "File" else "",
            progress=progress_bar,
            cancellation_event=cancellation_event,
        )
        if summary_result.traceback_text:
            logger.error("Summary workflow failed for session %s\n%s", session_id, summary_result.traceback_text)
    except CancelledError:
        logger.info("Summary cancelled for session %s", session_id)
        raise gr.Error("Summary cancelled")
    except gr.Error as exc:
        logger.warning("Summary request rejected for session %s: %s", session_id, exc)
        normalized_error = str(exc).strip("'\"")
        if normalized_error not in {"No input", "reCAPTCHA fail"}:
            if normalized_error == INVALID_PAPER_URL_MESSAGE:
                reason_code = "invalid_paper_url"
            else:
                reason_code = "network_timeout" if is_recoverable_error(exc) else "download_failure"
            summary_result = SummaryRunResult(
                status="timeout" if reason_code == "network_timeout" else "failed",
                message=str(exc),
                current_stage="Download",
                reason_codes=[reason_code],
                downloadable=False,
            )
            return _summary_callback_response(summary_result, file_path)
        raise gr.Error(f"{exc}\n详细日志：{GUI_LOG_PATH.resolve()}") from exc
    except Exception as exc:
        logger.exception("Summary failed for session %s", session_id)
        reason_code = model_request_rejection_code(exc) or (
            "network_timeout" if is_recoverable_error(exc) else "workflow_failure"
        )
        summary_result = SummaryRunResult(
            status="timeout" if reason_code == "network_timeout" else "failed",
            message=f"{type(exc).__name__}: {exc}",
            current_stage="Download" if file_path is None else "Workflow",
            reason_codes=[reason_code],
            downloadable=False,
        )
        return _summary_callback_response(summary_result, file_path)
    finally:
        with cancellation_event_lock:
            cancellation_event_map.pop(session_id, None)
        if state.get("session_id") == session_id:
            state["session_id"] = None

    return _summary_callback_response(
        summary_result or SummaryRunResult(status="failed", message="未知错误"),
        file_path,
    )

# Global setup
def queue_session_init() -> str:
    return uuid.uuid4().hex


def _queue_status_update(session_id: str, rendered: str):
    """Avoid repainting the Markdown panel when its text did not change."""
    with _paper_queues_lock:
        if _queue_render_cache.get(session_id) == rendered:
            return gr.update()
        _queue_render_cache[session_id] = rendered
    return gr.update(value=rendered)


def queue_refresh(session_id: str, state: dict | None) -> tuple:
    controller = _paper_queue_for(session_id)
    rendered = controller.render()
    if state and state.get("session_id") is not None:
        return (*_queue_submit_response(), _queue_status_update(session_id, rendered))
    finished = controller.take_result()
    result_updates = (
        _summary_callback_response(finished["result"], finished["pdf"])
        if finished is not None
        else _queue_submit_response()
    )
    return (*result_updates, _queue_status_update(session_id, rendered))


def queue_stop(session_id: str) -> str:
    controller = _paper_queue_for(session_id)
    controller.stop()
    return controller.render()


custom_blue = gr.themes.Color(
    c50="#E8F3FF",
    c100="#BEDAFF",
    c200="#94BFFF",
    c300="#6AA1FF",
    c400="#4080FF",
    c500="#165DFF",  # Primary color
    c600="#0E42D2",
    c700="#0A2BA6",
    c800="#061D79",
    c900="#03114D",
    c950="#020B33",
)

custom_css = """
    .secondary-text {color: #999 !important;}
    footer {visibility: hidden}
    .env-warning {color: #dd5500 !important;}
    .env-success {color: #559900 !important;}

    /* Add dashed border to input-file class */
    .input-file {
        border: 1.2px dashed #165DFF !important;
        border-radius: 6px !important;
    }

    .progress-bar-wrap {
        border-radius: 8px !important;
    }

    .progress-bar {
        border-radius: 8px !important;
    }

    .pdf-canvas canvas {
        width: 100%;
    }

    /* Keep the queue status steady while the timer polls in the background. */
    #queue-status,
    #queue-status.pending,
    #queue-status .pending,
    #queue-status * {
        transition: none !important;
    }
    #queue-status.pending,
    #queue-status .pending,
    div.pending:has(#queue-status) {
        opacity: 1 !important;
    }

    """

demo_recaptcha = """
    <script src="https://www.google.com/recaptcha/api.js?render=explicit" async defer></script>
    <script type="text/javascript">
        var onVerify = function(token) {
            el=document.getElementById('verify').getElementsByTagName('textarea')[0];
            el.value=token;
            el.dispatchEvent(new Event('input'));
        };
    </script>
    """

tech_details_string = f"""
                    <summary>技术细节</summary>
                    - GUI: 论文总结助手<br>
                    - 版本: {__version__}
                """
cancellation_event_map = {}
cancellation_event_lock = threading.RLock()


# The following code creates the GUI
with gr.Blocks(
    title="论文总结助手",
    theme=gr.themes.Default(
        primary_hue=custom_blue, spacing_size="md", radius_size="lg"
    ),
    css=custom_css,
    head=demo_recaptcha if flag_demo else "",
) as demo:
    with gr.Row():
        with gr.Column(scale=1):
            gr.Markdown("## 文件 | < 5 MB" if flag_demo else "## 文件")
            file_type = gr.Radio(
                choices=[("文件", "File"), ("链接", "Link")],
                label="类型",
                value="File",
            )
            file_input = gr.File(
                label="文件",
                file_count="single",
                file_types=[".pdf", ".doc", ".docx"],
                type="filepath",
                elem_classes=["input-file"],
            )
            link_input = gr.Textbox(
                label="链接",
                placeholder="https://arxiv.org/pdf/2601.00001",
                visible=False,
                interactive=True,
            )
            gr.Markdown("## 总结选项")
            page_range = gr.Radio(
                choices=[
                    ("全部", "All"),
                    ("第一页", "First"),
                    ("前5页", "First 5 pages"),
                    ("其他", "Others"),
                ],
                label="页面",
                value="All",
            )

            page_input = gr.Textbox(
                label="页面范围",
                visible=False,
                interactive=True,
            )

            max_assets = gr.Number(
                label="最多写入图表截图数",
                value=DEFAULT_MAX_ASSETS,
                precision=0,
                interactive=True,
            )

            def on_select_filetype(file_type):
                return (
                    gr.update(visible=file_type == "File"),
                    gr.update(visible=file_type == "Link"),
                    gr.update(value=None, visible=file_type == "File"),
                    gr.update(visible=file_type == "Link"),
                )

            def on_select_page(choice):
                if choice == "Others":
                    return gr.update(visible=True)
                else:
                    return gr.update(visible=False)

            output_title = gr.Markdown("## 已生成论文总结", visible=False)
            output_file_mono = gr.File(label="下载 Word 总结文档", visible=False)
            diagnostic_status = gr.Markdown(visible=False)
            diagnostic_files = gr.File(
                label="诊断文件（trace / verification / qa / acceptance / failure report）",
                file_count="multiple",
                visible=False,
            )
            recaptcha_response = gr.Textbox(
                label="reCAPTCHA响应", elem_id="verify", visible=False
            )
            recaptcha_box = gr.HTML('<div id="recaptcha-box"></div>')
            with gr.Row():
                summary_btn = gr.Button("生成论文总结", variant="primary")
                cancellation_btn = gr.Button("取消", variant="secondary")
            queue_status = gr.Markdown("队列为空。", elem_id="queue-status")
            gr.Markdown("""
### ⚠️ 使用说明：
- 总结会调用 config.json 中的 CODEX_BASE_URL、CODEX_API_KEY、CODEX_MODEL
- 程序会从 PDF 中抽取正文，并将识别到的图、表和关键公式截图直接写入 Word 文档
- 链接模式下点击生成会立即开始下载和翻译；忙时自动排队，队列区显示成功和失败清单
- 点击“取消”会同时停止本页单篇总结和本页队列任务，其他页面互不影响
- 同一页面重复点击生成只会取消本页旧任务，其他页面的任务互不影响
- 如遇到 API 频率限制，系统会自动重试（最多5次，间隔递增）
- 总结完成后可下载 docx 文档
""")
            page_range.select(on_select_page, page_range, page_input)

        with gr.Column(scale=2):
            gr.Markdown("## 预览")
            preview = PDF(label="文档预览", visible=True, height=2000)
            preview_hint = gr.Markdown(
                "链接模式会在生成时先下载论文，生成完成后再显示 PDF 预览。",
                visible=False,
            )

    file_type.select(
        on_select_filetype,
        file_type,
        [file_input, link_input, preview, preview_hint],
        js=(
            f"""
            (a,b)=>{{
                try{{
                    grecaptcha.render('recaptcha-box',{{
                        'sitekey':'{client_key}',
                        'callback':'onVerify'
                    }});
                }}catch(error){{}}
                return [a];
            }}
            """
            if flag_demo
            else ""
        ),
    )

    # Event handlers
    file_input.upload(
        lambda x: (gr.update(value=x, visible=True), gr.update(visible=False)),
        inputs=file_input,
        outputs=[preview, preview_hint],
        js=(
            f"""
            (a,b)=>{{
                try{{
                    grecaptcha.render('recaptcha-box',{{
                        'sitekey':'{client_key}',
                        'callback':'onVerify'
                    }});
                }}catch(error){{}}
                return [a];
            }}
            """
            if flag_demo
            else ""
        ),
    )

    state = gr.State({"session_id": None})
    queue_session = gr.State("")
    demo.load(queue_session_init, outputs=[queue_session])

    reset_summary_event = summary_btn.click(
        _reset_summary_view,
        inputs=[file_type],
        outputs=[
            output_file_mono,
            preview,
            output_title,
            preview_hint,
            diagnostic_status,
            diagnostic_files,
        ],
        queue=False,
        show_progress="hidden",
    )
    summary_event = reset_summary_event.then(
        summarize_file,
        inputs=[
            file_type,
            file_input,
            link_input,
            page_range,
            page_input,
            max_assets,
            recaptcha_response,
            state,
            queue_session,
        ],
        outputs=[
            output_file_mono,
            preview,
            output_title,
            preview_hint,
            diagnostic_status,
            diagnostic_files,
        ],
        concurrency_limit=2,
        show_progress="minimal",
    )
    summary_event.then(lambda: None, js="()=>{grecaptcha.reset()}" if flag_demo else "")

    cancellation_btn.click(
        stop_summary_file,
        inputs=[state, queue_session],
        queue=False,
        cancels=[summary_event],
    )

    queue_timer = gr.Timer(1.0)
    queue_timer.tick(
        queue_refresh,
        inputs=[queue_session, state],
        outputs=[
            output_file_mono,
            preview,
            output_title,
            preview_hint,
            diagnostic_status,
            diagnostic_files,
            queue_status,
        ],
        show_progress="hidden",
        queue=False,
    )


def parse_user_passwd(file_path: str) -> tuple:
    """
    Parse the user name and password from the file.

    Inputs:
        - file_path: The file path to read.
    Outputs:
        - tuple_list: The list of tuples of user name and password.
        - content: The content of the file
    """
    tuple_list = []
    content = ""
    if not file_path:
        return tuple_list, content
    if len(file_path) == 2:
        try:
            with open(file_path[1], "r", encoding="utf-8") as file:
                content = file.read()
        except FileNotFoundError:
            print(f"Error: File '{file_path[1]}' not found.")
    try:
        with open(file_path[0], "r", encoding="utf-8") as file:
            tuple_list = [
                tuple(line.strip().split(",")) for line in file if line.strip()
            ]
    except FileNotFoundError:
        print(f"Error: File '{file_path[0]}' not found.")
    return tuple_list, content


def _has_ipv6() -> bool:
    """Check whether the system can bind an IPv6 socket."""
    try:
        sock = socket.socket(socket.AF_INET6, socket.SOCK_STREAM)
        sock.close()
        return True
    except OSError:
        return False


def setup_gui(
    share: bool = False, auth_file: list = ["", ""], server_port=7860
) -> None:
    """
    Setup the GUI with the given parameters.

    Inputs:
        - share: Whether to share the GUI.
        - auth_file: The file path to read the user name and password.

    Outputs:
        - None
    """
    user_list, html = parse_user_passwd(auth_file)

    auth_kwargs = {}
    if len(user_list) > 0:
        auth_kwargs = {"auth": user_list, "auth_message": html}
    allowed_paths = [str(Path("paper_agent_files").resolve())]

    if flag_demo:
        demo.launch(
            server_name="0.0.0.0",
            max_file_size="5mb",
            inbrowser=True,
            allowed_paths=allowed_paths,
        )
        return

    _ensure_local_proxy_bypass()

    # Try binding addresses in order: "0.0.0.0" for IPv4, fallback to loopback
    bind_addresses = ["0.0.0.0", "127.0.0.1"]

    for addr in bind_addresses:
        try:
            demo.launch(
                server_name=addr,
                debug=True,
                inbrowser=True,
                share=share,
                server_port=server_port,
                allowed_paths=allowed_paths,
                **auth_kwargs,
            )
            return
        except Exception:
            print(
                f"Error launching GUI using {addr}.\n"
                "This may be caused by global mode of proxy software."
            )

    if not share:
        raise RuntimeError(
            "Unable to launch local Gradio GUI. If proxy software is running in "
            "global mode, add 127.0.0.1, localhost, and 0.0.0.0 to the proxy "
            "bypass list, or run with a different --serverport."
        )

    # Last resort for explicit share mode only.
    demo.launch(
        debug=True,
        inbrowser=True,
        share=True,
        server_port=server_port,
        allowed_paths=allowed_paths,
        **auth_kwargs,
    )


def _ensure_local_proxy_bypass() -> None:
    local_hosts = [
        "localhost",
        "127.0.0.1",
        "0.0.0.0",
        "::1",
    ]
    existing = os.environ.get("NO_PROXY") or os.environ.get("no_proxy") or ""
    parts = [part.strip() for part in existing.split(",") if part.strip()]
    seen = {part.lower() for part in parts}
    for host in local_hosts:
        if host.lower() not in seen:
            parts.append(host)
            seen.add(host.lower())
    value = ",".join(parts)
    os.environ["NO_PROXY"] = value
    os.environ["no_proxy"] = value


# For auto-reloading while developing
if __name__ == "__main__":
    logging.basicConfig(level=logging.DEBUG)
    setup_gui()
