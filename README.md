# FinalApproach

FinalApproach is a chat assistant for live aviation questions. You ask about a flight, a radar track, or a route, and it pulls the right live source, then writes one answer.

**Live demo:** https://final-approach-production-09392c8f.up.railway.app/ (Google sign-in required; 50k daily token cap per user)

For the routing design, state, and node flow, see [ARCHITECTURE.md](ARCHITECTURE.md).

It is a portfolio demo: real APIs, real Google login, local SQLite chat history. It is not a production operations platform.

## What it uses

| Source | Used for |
|--------|----------|
| FlightAware | Live commercial status for a flight number or tail (BA117, 9V-SKQ) |
| OpenSky | Live ADS-B when the question includes a 6-character icao24 hex |
| Tavily | Web research, NOTAMs, and finding a flight number when the user did not give one |
| Gemini File Search | Passenger-rights regulations and aircraft type-certificate data, for questions with no flight number |
| NOAA | Weather, only inside FlightAware, and only when that flight is delayed, holding, or diverted |

A question with no flight number, such as "Batik Air from KL to BLR", searches the web and then pauses so you can pick the ident. A greeting or a rewrite of the last answer does not call any of these.

## Run

Python 3.10+. You need a Google OAuth client for Streamlit, plus the API keys for the sources you want live.

```bash
cd aviation_agent
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Copy `.env.example` to `.env` and fill in the keys you have. The usual ones are `OPENAI_API_KEY` (supervisor and Mem0), `GOOGLE_API_KEY` (spokes and the final answer), `FLIGHTAWARE_API_KEY`, `TAVILY_API_KEY`, and OpenSky `OPENSKY_CLIENT_ID` / `OPENSKY_CLIENT_SECRET`. Put the Streamlit Google login block in `.streamlit/secrets.toml`. Do not commit either file.

If `FLIGHTAWARE_API_KEY` or `TAVILY_API_KEY` is missing, the app still runs, but that source returns built-in dummy data instead of live results, and the final answer may not say so. Set both keys before trusting an answer. Without OpenSky credentials, OpenSky falls back to anonymous access, which is still live but more rate-limited.

```bash
streamlit run app.py
```

Sign in with Google, open a chat, and send a question. Threads stay on this machine in `checkpoints.db`. Preferences such as "always report altitude in meters" are stored separately in local Mem0 and can show up in a later chat.

Tests run offline (no API keys, Redis is faked):

```bash
python -m pytest
```

## Daily token limit

Each signed-in user gets a daily LLM token budget, kept in Redis (`src/db/token_limiter.py`). Every OpenAI and Gemini call in a turn is counted: supervisor, OpenSky planner, candidate extraction, both RAG searches, synthesizer, and an estimate for Mem0 add. When a user is over budget, the app shows a message with the UTC reset time and does not run the graph. If Redis cannot be reached, turns are paused with a short message instead (fail-closed by default). The sidebar shows `used / limit tokens today`.

Without `REDIS_URL` (local dev) the limit is off and the app logs a warning. Details are in [ARCHITECTURE.md](ARCHITECTURE.md#17-token-budget-and-deployment).

## Deploy (one container)

`Dockerfile`, `scripts/entrypoint.sh` and `railway.toml` run the app as one Streamlit process. Run exactly one replica: local Qdrant (Mem0) locks its folder, and the chat stores are SQLite files. Mount one volume at `/data`.

| Env var | Purpose |
|---------|---------|
| `REDIS_URL` | Redis for the token limit. `rediss://` for TLS (Upstash, Railway) |
| `USER_DAILY_TOKEN_LIMIT` | Per user per UTC day. Default `50000` |
| `GLOBAL_DAILY_TOKEN_LIMIT` | All users per UTC day. Default `1000000`. `0` blocks every turn |
| `RATE_LIMIT_FAIL_MODE` | `closed` (default): block turns if Redis fails. `open`: allow them |
| `RATE_LIMIT_REQUIRE_REDIS` | `true` in the Dockerfile: block every turn if `REDIS_URL` is missing |
| `APP_BASE_URL`, `AUTH_COOKIE_SECRET`, `GOOGLE_CLIENT_ID`, `GOOGLE_CLIENT_SECRET` | The entrypoint writes `.streamlit/secrets.toml` from these. Optional `GOOGLE_SERVER_METADATA_URL` |
| `RIGHTS_RAG_STORE_ID`, `SPECS_RAG_STORE_ID` | File Search store ids, because `data/vectorstore/` is not in the repo |
| `DATA_DIR` | `/data` in the Dockerfile. Holds `checkpoints.db`, `auth_sessions.db`, `mem0_store/` |

Plus the API keys from `.env`.

## Try these

- `What's the live status of AI8303?`
- `What's the status of the Batik Air flight from KL to BLR?` then reply with one of the candidate idents.
- `Pull live OpenSky ADS-B telemetry for icao24 4cc2a3.`
- `How’s BA117 looking right now? Also pull live radar for aircraft code 4cc2a3.`
- `Research typical aircraft types on the Delhi–Singapore route.`
- `Rewrite your last answer as three bullet points.`
- `Always report altitudes in meters.`

## Limits

- Chat history and Mem0 are local files, not a hosted multi-user store. A deploy is one process on one volume.
- The token budget is checked before a turn and counted after it, so one turn can go past the limit. Mem0 add is an estimate.
- A tail number does not become an OpenSky hex. OpenSky needs the hex, or it says it cannot look the aircraft up.
- Discovery will not pick a flight for you. You reply with the ident.
- A flight number alone does not call OpenSky.
- Live OpenSky radar does not work on the hosted demo: OpenSky does not accept connections from Railway's servers. It works when you run the app locally.

## Routing checks

`scripts/create_langsmith_dataset.py` uploads labeled supervisor cases to LangSmith. `scripts/evaluate_routing.py` runs the supervisor against that dataset and scores intent, spokes, and the memory gate. That checks routing only. It does not call the live aviation APIs or grade the written answer.

Latest routing eval (6 Dec 2026): **289 of 300 runs (96.3%) route fully correctly**, meaning intent, spokes, and memory gate are all right. That is 100 cases, each run 3 times. Results, failures, and how to rerun it are in [ARCHITECTURE.md](ARCHITECTURE.md#16-evaluation-supervisor-routing).

Personal project. Not affiliated with FlightAware, OpenSky Network, NOAA, Google, OpenAI, Tavily, Mem0, or any airline.
