"""The speak path: where the text comes from, autostart, and one-shot mode."""

import io
import json
import os
import sys
from collections.abc import Callable
from pathlib import Path

import pytest

from tests.entrypoints.cli.conftest import FakeWire
from voxlektor.app.ports import PlatformInfo
from voxlektor.bootstrap import client
from voxlektor.contracts.protocol import MAX_FRAME
from voxlektor.domain.settings import Settings
from voxlektor.entrypoints import oneshot
from voxlektor.entrypoints.cli import speak
from voxlektor.entrypoints.cli.app import main


def test_file_text_is_read(wire: FakeWire, home: Path) -> None:
    notes = home / "notes.txt"
    notes.write_text("First line.\nSecond line.\n", encoding="utf-8")
    assert main(["-f", str(notes)]) == 0
    ((req),) = wire.requests
    assert req["text"] == "First line.\nSecond line.\n"


def test_empty_file_is_nothing_to_read(
    wire: FakeWire, home: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    notes = home / "empty.txt"
    notes.write_text("\n\n")
    assert main(["say", "-f", str(notes)]) == 0
    assert capsys.readouterr().out.strip() == "nothing to read"
    assert wire.requests == []


def test_missing_file_exits_1(
    wire: FakeWire, home: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(["-f", str(home / "nope.txt")]) == 1
    assert "cannot read" in capsys.readouterr().err
    assert wire.requests == []


def test_undecodable_file_exits_1(wire: FakeWire, home: Path) -> None:
    notes = home / "bad.txt"
    notes.write_bytes(b"\xff\xfe\xfa")
    assert main(["-f", str(notes)]) == 1
    assert wire.requests == []


def test_file_and_text_together_exit_1(
    wire: FakeWire, home: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    notes = home / "notes.txt"
    notes.write_text("x")
    assert main(["-f", str(notes), "hello"]) == 1
    assert "not both" in capsys.readouterr().err
    assert wire.requests == []


def test_say_without_text_on_a_terminal_exits_1(
    wire: FakeWire, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(["say"]) == 1
    assert "no text" in capsys.readouterr().err
    assert wire.requests == []


@pytest.fixture
def no_client(monkeypatch: pytest.MonkeyPatch) -> None:
    """Fail the test if the speak path builds a client (or autostarts a daemon)."""

    def forbidden(profile: object, flags: object) -> None:
        raise AssertionError("build_profile_client must not run for rejected text")

    monkeypatch.setattr(speak, "build_profile_client", forbidden)


@pytest.mark.usefixtures("no_client")
def test_too_long_file_exits_1_before_the_client(
    wire: FakeWire, home: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    notes = home / "long.txt"
    notes.write_bytes(b"a" * (MAX_FRAME + 1))
    assert main(["-f", str(notes)]) == 1
    assert "text too long" in capsys.readouterr().err
    assert wire.requests == []
    assert wire.ensured == 0


def test_file_of_exactly_max_frame_bytes_is_not_too_long(
    wire: FakeWire, home: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    notes = home / "edge.txt"
    notes.write_bytes(b"a" * MAX_FRAME)
    main(["-f", str(notes)])
    assert "text too long" not in capsys.readouterr().err


@pytest.mark.usefixtures("no_client")
def test_fifo_is_refused(wire: FakeWire, home: Path, capsys: pytest.CaptureFixture[str]) -> None:
    fifo = home / "pipe"
    os.mkfifo(fifo)
    assert main(["-f", str(fifo)]) == 1
    assert "not a regular file" in capsys.readouterr().err
    assert wire.requests == []


@pytest.mark.usefixtures("no_client")
def test_directory_is_refused(
    wire: FakeWire, home: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(["-f", str(home)]) == 1
    assert "not a regular file" in capsys.readouterr().err


@pytest.mark.usefixtures("no_client")
def test_too_long_stdin_exits_1_before_the_client(
    wire: FakeWire, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(sys, "stdin", io.StringIO("a" * (MAX_FRAME + 1)))
    assert main([]) == 1
    assert "text too long" in capsys.readouterr().err
    assert wire.ensured == 0


@pytest.mark.usefixtures("no_client")
def test_too_long_binary_stdin_is_read_bounded(
    wire: FakeWire, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    raw = io.BytesIO(b"a" * (3 * MAX_FRAME))
    monkeypatch.setattr(sys, "stdin", io.TextIOWrapper(raw, encoding="utf-8"))
    assert main([]) == 1
    assert "text too long" in capsys.readouterr().err
    assert raw.tell() <= MAX_FRAME + 1 + io.DEFAULT_BUFFER_SIZE  # never slurped whole


def test_binary_stdin_is_decoded(wire: FakeWire, monkeypatch: pytest.MonkeyPatch) -> None:
    raw = io.BytesIO("Zażółć gęślą jaźń.".encode())
    monkeypatch.setattr(sys, "stdin", io.TextIOWrapper(raw, encoding="utf-8"))
    assert main([]) == 0
    ((req),) = wire.requests
    assert req["text"] == "Zażółć gęślą jaźń."


@pytest.mark.usefixtures("no_client")
def test_undecodable_stdin_exits_1(
    wire: FakeWire, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(sys, "stdin", io.TextIOWrapper(io.BytesIO(b"\xff\xfe"), encoding="utf-8"))
    assert main([]) == 1
    assert "cannot read stdin" in capsys.readouterr().err


@pytest.mark.usefixtures("no_client")
def test_too_long_words_exit_1_before_the_client(
    wire: FakeWire, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(["say", "a" * (MAX_FRAME + 1)]) == 1
    assert "text too long" in capsys.readouterr().err


def test_autostart_off_reads_in_this_process(
    wire: FakeWire, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("VOXLEKTOR_AUTOSTART", "false")
    seen: list[tuple[str, Settings]] = []

    def fake_run(text: str, settings: Settings) -> int:
        seen.append((text, settings))
        return 0

    monkeypatch.setattr(oneshot, "run", fake_run)
    assert main(["-v", "f2-narrator", "-r", "1.5", "hello", "there"]) == 0
    ((text, settings),) = seen
    assert text == "hello there"
    assert settings.voice == "f2-narrator"
    assert settings.rate == 1.5
    assert settings.autostart is False
    assert wire.requests == []
    assert wire.ensured == 0


def test_one_shot_exit_code_is_passed_on(wire: FakeWire, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("VOXLEKTOR_AUTOSTART", "0")

    def failing_run(text: str, settings: Settings) -> int:
        return 2

    monkeypatch.setattr(oneshot, "run", failing_run)
    assert main(["hello"]) == 2


@pytest.mark.parametrize(
    "argv", [["say", "--volume", "20", "hi"], ["--volume", "20", "hi"], ["--volume=20", "hi"]]
)
def test_volume_flag_goes_into_the_request(wire: FakeWire, argv: list[str]) -> None:
    assert main(argv) == 0
    ((req),) = wire.requests
    assert req["volume"] == 20


def test_every_request_carries_the_effective_volume(
    wire: FakeWire, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert main(["hi"]) == 0
    assert wire.requests[-1]["volume"] == 50
    monkeypatch.setenv("VOXLEKTOR_VOLUME", "70")
    assert main(["hi"]) == 0
    assert wire.requests[-1]["volume"] == 70
    assert main(["--volume", "10", "hi"]) == 0
    assert wire.requests[-1]["volume"] == 10


@pytest.mark.parametrize("value", ["200", "-1", "loud"])
def test_invalid_volume_exits_1_before_any_request(
    wire: FakeWire, capsys: pytest.CaptureFixture[str], value: str
) -> None:
    assert main([f"--volume={value}", "hi"]) == 1
    assert wire.requests == []
    if value != "loud":
        assert "volume must be an integer between 0 and 100" in capsys.readouterr().err


def test_volume_reaches_one_shot_mode(wire: FakeWire, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("VOXLEKTOR_AUTOSTART", "false")
    seen: list[Settings] = []

    def fake_run(text: str, settings: Settings) -> int:
        seen.append(settings)
        return 0

    monkeypatch.setattr(oneshot, "run", fake_run)
    assert main(["--volume", "80", "hello"]) == 0
    assert [s.volume for s in seen] == [80]


@pytest.mark.parametrize(
    "argv", [["say", "--steps", "8", "hi"], ["--steps", "8", "hi"], ["--steps=8", "hi"]]
)
def test_steps_flag_goes_into_the_request(wire: FakeWire, argv: list[str]) -> None:
    assert main(argv) == 0
    ((req),) = wire.requests
    assert req["steps"] == 8


def test_every_request_carries_the_effective_steps(
    wire: FakeWire, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert main(["hi"]) == 0
    assert wire.requests[-1]["steps"] == 12
    monkeypatch.setenv("VOXLEKTOR_STEPS", "12")
    assert main(["hi"]) == 0
    assert wire.requests[-1]["steps"] == 12
    assert main(["--steps", "24", "hi"]) == 0
    assert wire.requests[-1]["steps"] == 24


@pytest.mark.parametrize("value", ["3", "33"])
def test_invalid_steps_exit_1_before_any_request(
    wire: FakeWire, capsys: pytest.CaptureFixture[str], value: str
) -> None:
    assert main([f"--steps={value}", "hi"]) == 1
    assert wire.requests == []
    assert "steps must be an integer between 4 and 32" in capsys.readouterr().err


def test_steps_reach_one_shot_mode(wire: FakeWire, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("VOXLEKTOR_AUTOSTART", "false")
    seen: list[Settings] = []

    def fake_run(text: str, settings: Settings) -> int:
        seen.append(settings)
        return 0

    monkeypatch.setattr(oneshot, "run", fake_run)
    assert main(["--steps", "8", "hello"]) == 0
    assert [s.steps for s in seen] == [8]


_CLAUDE = "[profiles.default]\nrate = 1.5\nvolume = 30\n[profiles.claude]\nrate = 1.25\nsteps = 8\n"


def _add_profiles(home: Path) -> None:
    config = home / "config" / "config.toml"
    config.write_text(config.read_text() + _CLAUDE)


@pytest.mark.parametrize("argv", [["say", "--profile", "claude", "hi"], ["--profile=claude", "hi"]])
def test_profile_values_reach_the_request(wire: FakeWire, home: Path, argv: list[str]) -> None:
    _add_profiles(home)
    assert main(argv) == 0
    ((req),) = wire.requests
    assert (req["rate"], req["steps"], req["volume"]) == (1.25, 8, 30)


def test_flags_beat_the_profile_and_the_profile_beats_env(
    wire: FakeWire, home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _add_profiles(home)
    monkeypatch.setenv("VOXLEKTOR_STEPS", "12")  # claude sets steps: the env does not win
    monkeypatch.setenv("VOXLEKTOR_VOLUME", "60")  # claude does not: the env beats default's 30
    assert main(["--profile", "claude", "--rate", "2.0", "hi"]) == 0
    ((req),) = wire.requests
    assert (req["rate"], req["steps"], req["volume"]) == (2.0, 8, 60)


def test_without_profile_the_default_profile_is_read(wire: FakeWire, home: Path) -> None:
    _add_profiles(home)
    assert main(["hi"]) == 0
    ((req),) = wire.requests
    assert (req["rate"], req["steps"]) == (1.5, 12)


@pytest.mark.parametrize(
    ("name", "message"),
    [("nobody", "unknown profile 'nobody'"), ("Bad Name", "invalid profile name 'Bad Name'")],
)
def test_unknown_or_invalid_profile_exits_1_before_any_request(
    wire: FakeWire, home: Path, capsys: pytest.CaptureFixture[str], name: str, message: str
) -> None:
    _add_profiles(home)
    assert main(["--profile", name, "hi"]) == 1
    assert message in capsys.readouterr().err
    assert wire.requests == []
    assert wire.ensured == 0


def test_profile_reaches_one_shot_mode(
    wire: FakeWire, home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _add_profiles(home)
    monkeypatch.setenv("VOXLEKTOR_AUTOSTART", "false")
    seen: list[Settings] = []

    def fake_run(text: str, settings: Settings) -> int:
        seen.append(settings)
        return 0

    monkeypatch.setattr(oneshot, "run", fake_run)
    assert main(["--profile", "claude", "hello"]) == 0
    assert [(s.rate, s.steps) for s in seen] == [(1.25, 8)]


def test_owner_group_tag_preempt_reach_the_request(wire: FakeWire) -> None:
    argv = ["say", "--owner", "pi", "--group", "g1", "--tag", "t1", "--preempt", "hello"]
    assert main(argv) == 0
    ((req),) = wire.requests
    assert (req["owner"], req["group"], req["tag"], req["preempt"]) == ("pi", "g1", "t1", True)


def test_absent_owner_group_tag_preempt_are_not_sent(wire: FakeWire) -> None:
    assert main(["say", "hello"]) == 0
    ((req),) = wire.requests
    assert not {"owner", "group", "tag", "preempt"} & req.keys()


def test_reserved_owner_exits_2_with_the_daemon_message(
    wire: FakeWire, capsys: pytest.CaptureFixture[str]
) -> None:
    wire.fail("speak", "invalid_argument", "owner 'cli' is reserved")
    assert main(["say", "--owner", "cli", "hello"]) == 1
    assert "reserved" in capsys.readouterr().err


def test_say_json_prints_the_reply_data(wire: FakeWire, capsys: pytest.CaptureFixture[str]) -> None:
    wire.replies["speak"] = {"ok": True, "data": {"queued": 1, "group": "g1"}}
    assert main(["say", "--json", "--group", "g1", "hello"]) == 0
    assert json.loads(capsys.readouterr().out) == {"queued": 1, "group": "g1"}


def _outdated_busy(wire: FakeWire, monkeypatch: pytest.MonkeyPatch) -> None:
    """An older daemon that refuses ``shutdown if_idle`` because another session is reading."""
    wire.replies["status"] = {"ok": True, "data": {"version": "0.0.1", "queued": 0}}
    wire.fail("shutdown", "busy", "the daemon is reading")

    def ensure(platform: PlatformInfo, ping: Callable[[], bool]) -> None:
        assert ping()

    monkeypatch.setattr(client, "ensure_daemon", ensure)


def test_outdated_busy_daemon_reported(
    wire: FakeWire, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _outdated_busy(wire, monkeypatch)
    wire.replies["speak"] = {"ok": True, "data": {"chunks": 1, "group": "g1"}}
    assert main(["say", "--json", "hello"]) == 0
    assert json.loads(capsys.readouterr().out) == {
        "chunks": 1,
        "group": "g1",
        "daemon_outdated": True,
    }
    assert wire.cmds == ["status", "shutdown", "speak"]
    assert wire.requests[1] == {"cmd": "shutdown", "if_idle": True}


def test_outdated_busy_daemon_without_json_prints_nothing(
    wire: FakeWire, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _outdated_busy(wire, monkeypatch)
    assert main(["say", "hello"]) == 0
    assert capsys.readouterr().out == ""
    assert wire.cmds == ["status", "shutdown", "speak"]
