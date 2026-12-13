import json
import stat
from pathlib import Path

import pytest
from google.auth.exceptions import RefreshError
from google.auth.transport.requests import Request
from google.oauth2.credentials import Credentials
from google_auth_oauthlib.flow import InstalledAppFlow

from phantomgpu import auth
from phantomgpu.core.errors import NotLoggedIn


@pytest.fixture(autouse=True)
def phantomgpu_home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    directory = tmp_path / "config"
    monkeypatch.setenv("PHANTOMGPU_HOME", str(directory))
    monkeypatch.delenv("PHANTOMGPU_CLIENT_SECRET", raising=False)
    return directory


@pytest.fixture
def client_secret_file(tmp_path: Path) -> Path:
    source = tmp_path / "desktop-client.json"
    source.write_text(
        json.dumps(
            {
                "installed": {
                    "client_id": "desktop-client",
                    "client_secret": "fake-client-secret",
                    "auth_uri": "https://example.invalid/authorize",
                    "token_uri": "https://example.invalid/token",
                    "redirect_uris": ["http://localhost"],
                }
            }
        ),
        encoding="utf-8",
    )
    return source


@pytest.fixture
def expired_token_file(phantomgpu_home: Path) -> Path:
    phantomgpu_home.mkdir()
    token_file = phantomgpu_home / "token.json"
    token_file.write_text(
        json.dumps(
            {
                "token": "expired-token",
                "refresh_token": "fake-refresh-token",
                "client_id": "desktop-client",
                "client_secret": "fake-client-secret",
                "expiry": "2000-01-01T00:00:00Z",
            }
        ),
        encoding="utf-8",
    )
    token_file.chmod(0o644)
    return token_file


def test_validate_rejects_web_client_without_leaking_values(client_secret_file: Path) -> None:
    config = json.loads(client_secret_file.read_bytes())["installed"]
    config["client_secret"] = "S3CR3T"
    client_secret_file.write_text(json.dumps({"web": config}), encoding="utf-8")

    with pytest.raises(ValueError, match="Desktop app") as error:
        auth.validate_client_secret(client_secret_file)

    assert "S3CR3T" not in str(error.value)


def test_validate_missing_fields(client_secret_file: Path) -> None:
    config = json.loads(client_secret_file.read_bytes())
    del config["installed"]["auth_uri"]
    del config["installed"]["redirect_uris"]
    client_secret_file.write_text(json.dumps(config), encoding="utf-8")

    with pytest.raises(ValueError) as error:
        auth.validate_client_secret(client_secret_file)

    assert "auth_uri" in str(error.value)
    assert "redirect_uris" in str(error.value)


@pytest.mark.parametrize("content", ["{invalid JSON", "[]", '{"installed": []}', '{"installed": {}, "web": {}}'])
def test_validate_rejects_invalid_json_or_shape(client_secret_file: Path, content: str) -> None:
    client_secret_file.write_text(content, encoding="utf-8")

    with pytest.raises(ValueError, match="JSON|installed"):
        auth.validate_client_secret(client_secret_file)


def test_install_sets_0600_and_location(client_secret_file: Path, phantomgpu_home: Path) -> None:
    installed = auth.install_client_secret(client_secret_file)

    assert installed == phantomgpu_home / "client_secret.json"
    assert installed.read_bytes() == client_secret_file.read_bytes()
    assert stat.S_IMODE(installed.stat().st_mode) == 0o600
    assert stat.S_IMODE(phantomgpu_home.stat().st_mode) == 0o700


def test_client_secret_defaults_to_user_config(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("PHANTOMGPU_HOME")
    monkeypatch.setenv("HOME", str(tmp_path))

    assert auth.client_secret_path() == tmp_path / ".config" / "phantomgpu" / "client_secret.json"


def test_load_credentials_missing_raises_not_logged_in() -> None:
    with pytest.raises(NotLoggedIn, match="phantomgpu login"):
        auth.load_credentials()


def test_load_credentials_refreshes_expired_token(expired_token_file: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def refresh(self: Credentials, request: Request) -> None:
        self.token = "new-token"

    monkeypatch.setattr(Credentials, "refresh", refresh)

    credentials = auth.load_credentials()

    assert credentials.token == "new-token"
    assert json.loads(expired_token_file.read_bytes())["token"] == "new-token"
    assert stat.S_IMODE(expired_token_file.stat().st_mode) == 0o600


def test_load_credentials_revoked_raises_not_logged_in(
    expired_token_file: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    original = expired_token_file.read_bytes()

    def refresh(self: Credentials, request: Request) -> None:
        raise RefreshError("fake sensitive OAuth response")

    monkeypatch.setattr(Credentials, "refresh", refresh)

    with pytest.raises(NotLoggedIn, match="phantomgpu login") as error:
        auth.load_credentials()

    assert "fake sensitive OAuth response" not in str(error.value)
    assert expired_token_file.read_bytes() == original


def test_load_credentials_rejects_invalid_token_file(expired_token_file: Path) -> None:
    expired_token_file.write_text("[]", encoding="utf-8")

    with pytest.raises(NotLoggedIn, match="phantomgpu login"):
        auth.load_credentials()


def test_authorized_session_uses_saved_credentials(expired_token_file: Path) -> None:
    token = json.loads(expired_token_file.read_bytes())
    token["token"] = "current-token"
    token["expiry"] = "2099-01-01T00:00:00Z"
    expired_token_file.write_text(json.dumps(token), encoding="utf-8")

    with auth.authorized_session() as session:
        assert session.credentials.token == "current-token"
        assert session.credentials.scopes == ["https://www.googleapis.com/auth/colaboratory"]


def test_client_secret_env_override(client_secret_file: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("PHANTOMGPU_CLIENT_SECRET", str(client_secret_file))

    assert auth.client_secret_path() == client_secret_file


def test_login_with_client_secret_installs_it_first(
    client_secret_file: Path, phantomgpu_home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    installed = phantomgpu_home / "client_secret.json"
    monkeypatch.setenv("PHANTOMGPU_CLIENT_SECRET", str(phantomgpu_home / "unused.json"))
    credentials = Credentials(token="access-token", refresh_token="fake-refresh-token")

    def run_local_server(self: InstalledAppFlow, *, port: int, open_browser: bool) -> Credentials:
        assert installed.read_bytes() == client_secret_file.read_bytes()
        assert stat.S_IMODE(installed.stat().st_mode) == 0o600
        assert self.oauth2session.scope == ["https://www.googleapis.com/auth/colaboratory"]
        assert port == 0
        assert open_browser is False
        return credentials

    monkeypatch.setattr(InstalledAppFlow, "run_local_server", run_local_server)

    assert auth.login(client_secret=client_secret_file, open_browser=False) is credentials
    token_file = phantomgpu_home / "token.json"
    assert json.loads(token_file.read_bytes())["refresh_token"] == "fake-refresh-token"
    assert stat.S_IMODE(token_file.stat().st_mode) == 0o600
