import json
import os
import tempfile
from pathlib import Path

from google.auth.exceptions import RefreshError
from google.auth.transport.requests import AuthorizedSession, Request
from google.oauth2.credentials import Credentials
from google_auth_oauthlib.flow import InstalledAppFlow

from phantomgpu.core.errors import NotLoggedIn

SCOPES: list[str] = ["https://www.googleapis.com/auth/colaboratory"]
SETUP_STEPS: list[tuple[str, str]] = [
    ("Create a Google Cloud project.", "https://console.cloud.google.com/projectcreate"),
    (
        "Enable the Colab API in your project.",
        "https://console.cloud.google.com/apis/library/colaboratory.googleapis.com",
    ),
    ("Configure your app in Google Auth Platform.", "https://console.cloud.google.com/auth/overview"),
    (
        "Set the audience to External and add your Google account as a test user.",
        "https://console.cloud.google.com/auth/audience",
    ),
    (
        "Create an OAuth client with the Desktop app type and download its JSON file.",
        "https://console.cloud.google.com/auth/clients",
    ),
]

_CLIENT_SECRET_FIELDS = {"client_id", "client_secret", "auth_uri", "token_uri", "redirect_uris"}
_LOGIN_REQUIRED = "Run phantomgpu login to sign in."


def config_dir() -> Path:
    configured = os.environ.get("PHANTOMGPU_HOME")
    directory = Path(configured).expanduser() if configured else Path.home() / ".config" / "phantomgpu"
    directory.mkdir(mode=0o700, parents=True, exist_ok=True)
    return directory


def client_secret_path() -> Path:
    configured = os.environ.get("PHANTOMGPU_CLIENT_SECRET")
    return Path(configured).expanduser() if configured else config_dir() / "client_secret.json"


def _validated_client_secret(path: Path) -> bytes:
    try:
        contents = path.read_bytes()
    except FileNotFoundError:
        raise ValueError("OAuth client secret file was not found.") from None
    except OSError:
        raise ValueError("Could not read the OAuth client secret file.") from None

    try:
        config = json.loads(contents)
    except ValueError:
        raise ValueError("OAuth client secret file must contain valid JSON.") from None

    if not isinstance(config, dict):
        raise ValueError("OAuth client secret JSON must contain a single 'installed' object.")
    if "web" in config and "installed" not in config:
        raise ValueError("In Google Auth Platform, create a Desktop app client.")
    if config.keys() != {"installed"} or not isinstance(config["installed"], dict):
        raise ValueError("OAuth client secret JSON must contain a single 'installed' object.")

    missing = _CLIENT_SECRET_FIELDS.difference(config["installed"])
    if missing:
        raise ValueError(f"OAuth client secret file is missing required fields: {', '.join(sorted(missing))}.")
    return contents


def validate_client_secret(path: Path) -> None:
    _validated_client_secret(path)


def _write_private_file(path: Path, contents: bytes) -> None:
    fd, filename = tempfile.mkstemp(dir=path.parent)
    temporary_path = Path(filename)
    try:
        with os.fdopen(fd, "wb") as stream:
            os.fchmod(stream.fileno(), 0o600)
            stream.write(contents)
        temporary_path.replace(path)
    finally:
        temporary_path.unlink(missing_ok=True)


def install_client_secret(src: Path) -> Path:
    contents = _validated_client_secret(src)
    destination = config_dir() / "client_secret.json"
    _write_private_file(destination, contents)
    return destination


def login(*, client_secret: Path | None = None, open_browser: bool = True) -> Credentials:
    if client_secret is None:
        path = client_secret_path()
        validate_client_secret(path)
    else:
        path = install_client_secret(client_secret)

    flow = InstalledAppFlow.from_client_secrets_file(str(path), scopes=SCOPES)
    credentials = flow.run_local_server(port=0, open_browser=open_browser)
    _write_private_file(config_dir() / "token.json", credentials.to_json().encode("utf-8"))
    return credentials


def load_credentials() -> Credentials:
    path = config_dir() / "token.json"
    try:
        info = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(info, dict):
            raise ValueError("Token JSON must contain an object.")
        credentials = Credentials.from_authorized_user_info(info, scopes=SCOPES)
    except (FileNotFoundError, ValueError):
        raise NotLoggedIn(_LOGIN_REQUIRED) from None

    if not credentials.valid:
        try:
            credentials.refresh(Request())
        except RefreshError:
            raise NotLoggedIn(_LOGIN_REQUIRED) from None
        _write_private_file(path, credentials.to_json().encode("utf-8"))
    return credentials


def authorized_session() -> AuthorizedSession:
    return AuthorizedSession(load_credentials())
