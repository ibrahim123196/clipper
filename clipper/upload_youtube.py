"""Upload a vertical clip to YouTube as a Short (YouTube Data API v3).

One-time setup:
  1. console.cloud.google.com -> new project -> enable "YouTube Data API v3"
  2. OAuth consent screen (External) -> add your Google account as a test user
  3. Credentials -> OAuth client ID -> "Desktop app" -> download JSON as client_secret.json
First run opens a browser to log in; the token is cached in yt_token.json.
"""
from __future__ import annotations

from pathlib import Path

SCOPES = ["https://www.googleapis.com/auth/youtube.upload"]
LAST_CHANNEL: dict = {}        # {"id": ..., "title": ...} of the channel the last upload went to


def _service(client_secret: Path, token: Path):
    from google.auth.transport.requests import Request
    from google.oauth2.credentials import Credentials
    from google_auth_oauthlib.flow import InstalledAppFlow
    from googleapiclient.discovery import build

    creds = Credentials.from_authorized_user_file(str(token), SCOPES) if token.exists() else None
    if not creds or not creds.valid:
        if creds and creds.expired and creds.refresh_token:
            creds.refresh(Request())
        else:
            creds = InstalledAppFlow.from_client_secrets_file(str(client_secret), SCOPES).run_local_server(port=0)
        token.write_text(creds.to_json())
    return build("youtube", "v3", credentials=creds)


def upload(video: Path, title: str, description: str, tags: list[str], privacy: str = "public",
           client_secret: Path = Path("client_secret.json"), token: Path = Path("yt_token.json")) -> str:
    return upload_as(_service(client_secret, token), video, title, description, tags, privacy)


def upload_with_credentials(creds, video: Path, title: str, description: str, tags: list[str],
                            privacy: str = "private") -> str:
    """Public site: upload to the signed-in user's own channel with their token."""
    from googleapiclient.discovery import build
    return upload_as(build("youtube", "v3", credentials=creds, cache_discovery=False),
                     video, title, description, tags, privacy)


def upload_as(yt, video: Path, title: str, description: str, tags: list[str], privacy: str = "private") -> str:
    from googleapiclient.http import MediaFileUpload

    if "#shorts" not in (title + description).lower():
        description = (description + "\n\n#Shorts").strip()
    body = {
        "snippet": {"title": title[:100], "description": description[:5000], "tags": tags[:15],
                    "categoryId": "20"},          # 20 = Gaming, 23 = Comedy, 24 = Entertainment
        "status": {"privacyStatus": privacy, "selfDeclaredMadeForKids": False},
    }
    req = yt.videos().insert(part="snippet,status", body=body,
                             media_body=MediaFileUpload(str(video), chunksize=-1, resumable=True))
    resp = None
    while resp is None:
        status, resp = req.next_chunk()
        if status:
            print(f"[youtube] {int(status.progress() * 100)}%")
    vid = resp["id"]
    sn = resp.get("snippet") or {}
    if sn.get("channelId"):
        LAST_CHANNEL.update({"id": sn["channelId"], "title": sn.get("channelTitle", "")})
    print(f"[youtube] uploaded https://youtube.com/shorts/{vid}")
    return vid
