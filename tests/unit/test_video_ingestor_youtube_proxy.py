from pathlib import Path

import pytest

from lecturelog.domain.exceptions import MediaIngestError
from lecturelog.domain.media_source import VideoUrlSource
from lecturelog.domain.ports import CookieStatus, CookieStore
from lecturelog.infrastructure.media.video_ingestor import VideoIngestor

PROXY_URL = "socks5://alice:s3cr3t@proxy.example:1080"


class RecordingCookieStore(CookieStore):
    """Отдаёт cookies и считает, сколько раз к ним обращались."""

    def __init__(self, content: bytes | None):
        self._content = content
        self.reads = 0

    async def save(self, content): ...

    async def get(self):
        self.reads += 1
        return self._content

    async def status(self):
        return CookieStatus(exists=self._content is not None, updated_at=None, size=0)

    async def delete(self): ...


def _fake_exec_factory(calls, *, download_code=0, download_stderr=b""):
    async def fake_exec(*argv, **kwargs):
        calls.append(list(argv))
        is_preflight = "--simulate" in argv

        class Process:
            returncode = 0 if is_preflight else download_code

            async def communicate(self):
                if self.returncode:
                    return b"", download_stderr
                if is_preflight:
                    return b"", b""
                template = argv[argv.index("-o") + 1]
                output = Path(template.replace("%(ext)s", "mp4"))
                output.write_bytes(b"video")
                return f"{output}\n".encode(), b""

        return Process()

    return fake_exec


def _proxy_values(argv: list[str]) -> list[str]:
    values = []
    for index, item in enumerate(argv):
        if item == "--proxy":
            values.append(argv[index + 1])
        elif item.startswith("--proxy="):
            values.append(item.split("=", 1)[1])
    return values


@pytest.fixture
def calls(monkeypatch):
    recorded: list[list[str]] = []
    monkeypatch.setattr(
        "lecturelog.infrastructure.media.video_ingestor.asyncio.create_subprocess_exec",
        _fake_exec_factory(recorded),
    )
    return recorded


@pytest.mark.asyncio
async def test_youtube_with_proxy_uses_proxy_and_skips_cookies(calls, tmp_path):
    cookie_store = RecordingCookieStore(b"COOKIEDATA")
    ingestor = VideoIngestor(cookie_store=cookie_store, youtube_proxy=PROXY_URL)

    await ingestor.ingest(VideoUrlSource(url="https://youtu.be/x"), output_dir=tmp_path / "out")

    assert len(calls) == 1
    argv = calls[0]
    assert _proxy_values(argv) == [PROXY_URL]
    assert "--cookies" not in argv
    assert cookie_store.reads == 0


@pytest.mark.asyncio
async def test_youtube_without_proxy_keeps_cookies_fallback(calls, tmp_path):
    cookie_store = RecordingCookieStore(b"COOKIEDATA")
    ingestor = VideoIngestor(cookie_store=cookie_store)

    await ingestor.ingest(VideoUrlSource(url="https://youtu.be/x"), output_dir=tmp_path / "out")

    argv = calls[0]
    assert _proxy_values(argv) == []
    assert argv[argv.index("--cookies") + 1].endswith("cookies.txt")
    assert cookie_store.reads == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("proxy", ["", "   "])
async def test_blank_proxy_is_treated_as_unset(calls, tmp_path, proxy):
    cookie_store = RecordingCookieStore(b"COOKIEDATA")
    ingestor = VideoIngestor(cookie_store=cookie_store, youtube_proxy=proxy)

    await ingestor.ingest(VideoUrlSource(url="https://youtu.be/x"), output_dir=tmp_path / "out")

    argv = calls[0]
    assert _proxy_values(argv) == []
    assert "--cookies" in argv
    assert cookie_store.reads == 1


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "url",
    [
        "https://x.com/i/status/2078106556634124335",
        "https://cdn.example/video",
    ],
)
async def test_non_youtube_sources_never_use_proxy(calls, tmp_path, url):
    cookie_store = RecordingCookieStore(b"COOKIEDATA")
    ingestor = VideoIngestor(cookie_store=cookie_store, youtube_proxy=PROXY_URL)

    await ingestor.ingest(VideoUrlSource(url=url), output_dir=tmp_path / "out")

    assert calls
    for argv in calls:
        assert _proxy_values(argv) == []
        assert "--cookies" not in argv


@pytest.mark.asyncio
async def test_proxy_credentials_are_redacted_from_diagnostic(monkeypatch, tmp_path):
    recorded: list[list[str]] = []
    monkeypatch.setattr(
        "lecturelog.infrastructure.media.video_ingestor.asyncio.create_subprocess_exec",
        _fake_exec_factory(
            recorded,
            download_code=1,
            download_stderr=(
                b"ERROR: Unable to download webpage: socks5://alice:s3cr3t@proxy.example:1080 "
                b"socks5://dave:pa/ss@slash.example:1080 "
                b"(--proxy http://bob:hunter2@other.example:3128) "
                b"--proxy=http://carol:pa55w0rd@third.example:8080 "
                b"Proxy-Authorization: Basic dXNlcjpwYXNz"
            ),
        ),
    )
    ingestor = VideoIngestor(youtube_proxy=PROXY_URL)

    with pytest.raises(MediaIngestError) as caught:
        await ingestor.ingest(
            VideoUrlSource(url="https://youtu.be/x"),
            output_dir=tmp_path / "out",
        )

    diagnostic = caught.value.diagnostic
    for secret in (
        "s3cr3t",
        "pa/ss",
        "hunter2",
        "pa55w0rd",
        "dXNlcjpwYXNz",
        "alice",
        "bob",
        "carol",
        "dave",
    ):
        assert secret not in diagnostic
    assert "@proxy.example" not in diagnostic
    assert "@slash.example" not in diagnostic


@pytest.mark.asyncio
async def test_schemeless_proxy_credentials_are_redacted_from_diagnostic(monkeypatch, tmp_path):
    recorded: list[list[str]] = []
    schemeless_proxy = "eve:topsecret@proxy.example:1080"
    monkeypatch.setattr(
        "lecturelog.infrastructure.media.video_ingestor.asyncio.create_subprocess_exec",
        _fake_exec_factory(
            recorded,
            download_code=1,
            download_stderr=b"ERROR: proxy connect failed for eve:topsecret@proxy.example:1080",
        ),
    )
    ingestor = VideoIngestor(youtube_proxy=schemeless_proxy)

    with pytest.raises(MediaIngestError) as caught:
        await ingestor.ingest(
            VideoUrlSource(url="https://youtu.be/x"),
            output_dir=tmp_path / "out",
        )

    diagnostic = caught.value.diagnostic
    assert "eve" not in diagnostic
    assert "topsecret" not in diagnostic
    assert "@proxy.example" not in diagnostic
