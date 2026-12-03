# Clipper — auto-clip streams to YouTube Shorts & Instagram Reels

Paste a YouTube link → it finds the funniest / most hype moments → cuts vertical 9:16 clips
with animated captions → uploads them to YouTube Shorts and/or Instagram Reels.

## How it finds the good moments

| Signal | What it catches | Weight |
|---|---|---|
| **Live chat replay** | chat speed explodes + "LMAO / KEKW / 💀 / CLIP IT" spam (shifted back ~7s because chat reacts late) | 40% |
| **Audio loudness spikes** | screaming, rage, big reactions | 25% |
| **YouTube "Most Replayed" heatmap** | parts viewers rewatched the most | 25% |
| **Transcript keywords** | "no way", "oh my god", laughing, "clip that" | 10% |

Signals are combined into a per-second "hype score", peaks are picked (at least 60s apart),
each window is grown to include the setup before the peak and snapped to sentence boundaries.
Then an **AI judge** (Gemini, DeepSeek, Groq, Claude… your choice) reads the transcript + chat for each candidate, throws out the
ones that need too much context, tightens the cut, and writes the title, caption and hashtags.

## Easiest way: the web app (Windows)

1. Install **Python** (tick "Add python.exe to PATH") and **ffmpeg**.
2. Copy `.env.example` to a new file named `.env` and paste in your keys (optional, see below).
3. **Double-click `start.bat`.** The first time, it installs everything (a few minutes).
   Then your browser opens at **http://localhost:8000**.
4. Paste a YouTube link → **Find clips** → watch the progress → preview each clip,
   edit the title/caption → click **YouTube** or **Instagram** to post it.

From VS Code instead: open the terminal (Ctrl+`) and run `python -m clipper.web`.
Keep that window open while you use the page; closing it stops the app.
All clips are saved in the `output/jobs/` folder.

## Install (manual / command line)

```bash
# needs Python 3.10+ and ffmpeg (with libass) on PATH
pip install -r requirements.txt
```

GPU (NVIDIA) strongly recommended for transcription: use `--whisper-model large-v3 --device cuda`.
On CPU use `--whisper-model small` (default) — a 3-hour stream will take a while.

## Use

```bash
# 1. Just make clips (no upload) – check output/<video-id>/clips/
python -m clipper.main run "https://www.youtube.com/watch?v=VIDEO_ID" --top 5 --hook

# 2. Make clips and upload
python -m clipper.main run URL --top 3 --upload youtube,instagram --privacy public

# 3. Fully automatic: watch a channel, clip every new stream once it ends
python -m clipper.main watch "https://www.youtube.com/@CHANNEL/streams" --every 30 --upload youtube,instagram --privacy public
```

Useful flags: `--layout crop` (centre crop instead of blurred background, good for IRL streams),
`--no-ai` (signals only, free), `--min-ai-score 7` (stricter), `--max-len 45`, `--cookies cookies.txt`
(if YouTube asks yt-dlp to sign in).

Every run writes `clips.json` with timings, scores, titles and upload IDs.

## AI provider (optional, cheap or free)

The AI judge picks the best moments, writes titles/captions and fixes Hinglish spelling.
Pick any provider in the **AI provider** panel on the webpage (paste key -> Save & test), or in `.env`:

| Provider | Cost | Get a key |
|---|---|---|
| Google Gemini (default model: Flash) | free tier, then cheap | aistudio.google.com/apikey |
| DeepSeek | very cheap | platform.deepseek.com |
| Groq | free tier with daily limits | console.groq.com |
| OpenAI / OpenRouter / Claude | paid | their consoles |
| Ollama | free, runs on your PC | ollama.com |

Without any AI the app still works: it picks moments from loudness, chat and replay data.

**Sharing the app with other people:** don't ship your key inside the app — anyone could copy it.
Put it on a small server you control that calls the AI for them (set `AI_BASE_URL` to point there).

## Upload setup

### YouTube Shorts
1. https://console.cloud.google.com → new project → enable **YouTube Data API v3**
2. OAuth consent screen → External → add your Google account as a test user
3. Credentials → OAuth client ID → **Desktop app** → download as `client_secret.json` into this folder
4. First upload opens a browser to log in; token saved to `yt_token.json`

Limits: the default API quota allows only a handful of uploads/day; request more in the Cloud console.
Uploads from API projects that haven't passed Google's audit have historically been locked to
private — if yours come out private, apply for the YouTube API compliance audit.

### Instagram Reels
1. Switch the Instagram account to **Professional** (Creator or Business)
2. https://developers.facebook.com → create app → add **Instagram** product (Instagram Login)
3. Get permission `instagram_business_content_publish`, generate a **long-lived** user token
4. Set env vars:
   ```bash
   export IG_USER_ID=1784...
   export IG_ACCESS_TOKEN=IGAA...
   # export IG_GRAPH_HOST=graph.facebook.com   # only if you use Facebook Login instead
   ```
Limit: 50 API posts per account per 24h. For other people's accounts your app needs Meta App Review.

## ⚠️ Rights — read this

Downloading and reuploading someone else's stream can get your accounts struck for copyright and
breaks YouTube's Terms unless you have permission. Safe options:
- clip **your own** streams, or streams of creators you have a deal with (many big streamers run
  official clipping programs and pay clippers),
- or run it as a tool for streamers who connect *their own* accounts.

The caption automatically credits the source (`Full stream: <link>`).

## Ideas to improve next
- Face-cam detection to stack facecam on top + gameplay below (the classic split layout)
- Laughter detection model on the audio (e.g. a YAMNet "Laughter" class)
- Train your own ranker on which past clips got the most views
- A small web dashboard to approve clips before they post
