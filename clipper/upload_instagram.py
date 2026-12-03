"""Upload a clip as an Instagram Reel (Instagram Graph API, resumable upload,
so the file does NOT need to be hosted on a public URL).

Requirements:
  - Instagram Professional account (Business or Creator)
  - A Meta developer app with Instagram API + permission instagram_business_content_publish
    (or instagram_content_publish if you use Facebook Login)
  - env IG_USER_ID and IG_ACCESS_TOKEN (long-lived token)
  - env IG_GRAPH_HOST: graph.instagram.com (Instagram Login, default) or graph.facebook.com (Facebook Login)
"""
from __future__ import annotations

import os
import time
from pathlib import Path

import requests

VERSION = os.environ.get("IG_API_VERSION", "v21.0")


def upload(video: Path, caption: str, share_to_feed: bool = True,
           user_id: str | None = None, token: str | None = None) -> str:
    user_id = user_id or os.environ["IG_USER_ID"]
    token = token or os.environ["IG_ACCESS_TOKEN"]
    host = os.environ.get("IG_GRAPH_HOST", "graph.instagram.com")
    base = f"https://{host}/{VERSION}"

    # 1) create a resumable Reels container
    r = requests.post(f"{base}/{user_id}/media", data={
        "media_type": "REELS", "upload_type": "resumable", "caption": caption[:2200],
        "share_to_feed": str(share_to_feed).lower(), "access_token": token}, timeout=60)
    r.raise_for_status()
    container = r.json()["id"]
    upload_uri = r.json().get("uri") or f"https://rupload.facebook.com/ig-api-upload/{VERSION}/{container}"

    # 2) push the bytes
    data = video.read_bytes()
    r = requests.post(upload_uri, data=data, timeout=600, headers={
        "Authorization": f"OAuth {token}", "offset": "0", "file_size": str(len(data))})
    r.raise_for_status()

    # 3) wait for Instagram to process it
    for _ in range(60):
        st = requests.get(f"{base}/{container}", params={"fields": "status_code,status",
                                                         "access_token": token}, timeout=30).json()
        code = st.get("status_code")
        print(f"[instagram] processing: {code}")
        if code == "FINISHED":
            break
        if code in ("ERROR", "EXPIRED"):
            raise RuntimeError(f"Instagram processing failed: {st}")
        time.sleep(10)
    else:
        raise TimeoutError("Instagram took too long to process the reel")

    # 4) publish
    r = requests.post(f"{base}/{user_id}/media_publish",
                      data={"creation_id": container, "access_token": token}, timeout=60)
    r.raise_for_status()
    media_id = r.json()["id"]
    print(f"[instagram] published reel id {media_id}")
    return media_id
