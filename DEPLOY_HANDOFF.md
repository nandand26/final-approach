# Deploy handoff: FinalApproach on Railway with a Redis token limit

Branch `feat/redis-deploy`, from `main` at `a27856b`. Feature commit `78910e5`. Not pushed.

## 1. What was built and verified (10 Dec 2026)

### Files

| File | What changed |
|------|--------------|
| `src/db/token_limiter.py` | New. Redis counters `fa:tokens:user:{user_id}:{YYYY-MM-DD}` and `fa:tokens:global:{YYYY-MM-DD}` (UTC day, 48 h TTL). `check_budget()` and `record_usage()` |
| `src/token_usage.py` | New. Counts each turn's OpenAI and Gemini tokens |
| `src/paths.py` | New. `DATA_DIR` for `checkpoints.db`, `auth_sessions.db`, `mem0_store/` |
| `app.py` | Budget check before any graph call (new turn or resume). Usage recorded in a `finally`. Sidebar usage bar |
| `src/graph/nodes.py` | Token hooks only: `copy_context()` for the OpenSky planner pool, and a Mem0 add estimate. Mem0 default path from `src/paths.py`. Routing, prompts, `clarification_node`, `interrupt()` and `CandidateFlights` are unchanged |
| `src/graph/workflow.py`, `src/db/auth_db.py` | DB path from `src/paths.py` |
| `src/tools/rag_search.py` | `RIGHTS_RAG_STORE_ID` / `SPECS_RAG_STORE_ID` override the store file. Gemini usage recorded |
| `scripts/entrypoint.sh` | New. Writes `.streamlit/secrets.toml` (`[auth]`) from env, then starts Streamlit |
| `Dockerfile`, `.dockerignore`, `railway.toml` | New |
| `tests/test_token_limiter.py`, `tests/test_prod_config.py`, `pytest.ini` | New tests. `pytest.ini` stops pytest from collecting the live-API script `test_apis.py` |
| `requirements.txt` | Added `redis>=5.0.0`, `fakeredis>=2.20.0` |
| `README.md`, `ARCHITECTURE.md` (new §17), `.env.example`, `.gitignore` | Docs and env names |

### Checks run

| Check | Result |
|-------|--------|
| `python -m pytest` | **54 passed**, offline (3 manifest, 30 limiter and usage, 21 prod config) |
| Docker build | **Not run.** Docker is not installed on this Mac. Railway's build tomorrow will be the first real image build |
| Boot check instead | `env -i PATH=... PORT=8765 DATA_DIR=<scratch> sh scripts/entrypoint.sh` started Streamlit, and `curl http://127.0.0.1:8765/_stcore/health` returned `ok`. The local `secrets.toml` checksum was unchanged |
| `app.py` end to end, no API calls | Streamlit `AppTest` with a logged-in user, fakeredis, and a fake `app_graph.stream`. Turns 1 and 2 ran and recorded 600 and then 1,200 tokens (limit 1,000). Turn 3 was blocked before the graph, showed the quota message, and the sidebar showed `1,200 / 1,000 tokens today`. Local DBs unchanged |
| Live API call with the new code | **Not run.** No OpenAI, Gemini, or Redis call was made |
| Deploy CLIs | `railway`, `flyctl`, `gcloud`, `docker`: none installed |

## 2. Morning checklist

### Step 0. Review and push (you)

```bash
cd ~/dev/aviation_ai_project/aviation_agent
git log --oneline main..feat/redis-deploy
git diff main..feat/redis-deploy -- src/graph/nodes.py
source .venv/bin/activate
pip install -r requirements.txt
python -m pytest
git push -u origin feat/redis-deploy
```

Railway can deploy straight from this branch. Merge to `main` when you are happy.

### Step 1. Redis

Pick one.

**A. Railway Redis (simplest, same project).**
1. In the Railway project: **+ New** → **Database** → **Redis**.
2. You will reference its `REDIS_URL` variable from the app service in Step 3: `REDIS_URL=${{Redis.REDIS_URL}}`. Check the exact variable name on the Redis service's **Variables** tab.

**B. Upstash free tier.**
1. https://console.upstash.com → **Create Database** → Redis. Pick the region closest to your Railway region. Keep TLS on.
2. Copy the connection string that starts with `rediss://`. That is `REDIS_URL`.
3. Check the free-tier command quota on the Upstash pricing page. Each page view does 1 `MGET` (the sidebar bar). Each turn does 1 more `MGET` and one `MULTI/EXEC` with 2 `INCRBY` and 2 `EXPIRE`.

### Step 2. Railway service

1. https://railway.com → **New Project** → **Deploy from GitHub repo** → pick this repo. The repo root is `aviation_agent/`, which holds the `Dockerfile` and `railway.toml`.
2. Service **Settings** → **Source**: set the branch to `feat/redis-deploy` (or `main` after you merge).
3. Service → **Volumes**: **Add volume**, mount path **`/data`**. Railway allows one replica for a service with a volume, which is what this app needs. Leave replicas at 1.
4. Service **Settings** → **Networking** → **Generate Domain**. Copy it, for example `https://finalapproach-production.up.railway.app`. This is `APP_BASE_URL`.
5. Set the variables from Step 3 before the first deploy finishes. With none of the auth variables set, Google login fails. With no `REDIS_URL`, every turn is blocked (`RATE_LIMIT_REQUIRE_REDIS=true` in the Dockerfile).

CLI alternative, if you prefer: `brew install railway`, then `railway login`, `railway link`, `railway up`. These are interactive, so I did not run them.

### Step 3. Variables (names only; where each value comes from)

| Variable | Value from |
|----------|------------|
| `OPENAI_API_KEY` | `.env` |
| `GOOGLE_API_KEY` | `.env` |
| `SUPERVISOR_MODEL` | `.env` |
| `SPOKE_MODEL` | `.env` |
| `FLIGHTAWARE_API_KEY` | `.env` |
| `TAVILY_API_KEY` | `.env` |
| `OPENSKY_CLIENT_ID` | `.env` |
| `OPENSKY_CLIENT_SECRET` | `.env` |
| `LANGCHAIN_TRACING_V2`, `LANGCHAIN_ENDPOINT`, `LANGCHAIN_API_KEY`, `LANGCHAIN_PROJECT` | `.env`. Optional, see risk 6 |
| `REDIS_URL` | Step 1 (`${{Redis.REDIS_URL}}` or the Upstash `rediss://` string) |
| `APP_BASE_URL` | Step 2.4, `https://...`, no trailing slash |
| `AUTH_COOKIE_SECRET` | New random value: `python3 -c "import secrets; print(secrets.token_hex(32))"` |
| `GOOGLE_CLIENT_ID` | `.streamlit/secrets.toml`, `[auth] client_id` |
| `GOOGLE_CLIENT_SECRET` | `.streamlit/secrets.toml`, `[auth] client_secret` |
| `RIGHTS_RAG_STORE_ID` | `data/vectorstore/file_search_stores.json`, key `rights` |
| `SPECS_RAG_STORE_ID` | `data/vectorstore/file_search_stores.json`, key `specs` |
| `USER_DAILY_TOKEN_LIMIT` | Optional. Default `50000` |
| `GLOBAL_DAILY_TOKEN_LIMIT` | Optional. Default `1000000`. `0` stops all turns (kill switch) |

Do not set these: `PORT` (Railway sets it), `DATA_DIR`, `MEM0_DIR`, `RATE_LIMIT_REQUIRE_REDIS` (all set in the Dockerfile), `MEM0_VECTOR_PATH`. `GOOGLE_SERVER_METADATA_URL` defaults to Google's.

To print the two store ids in your own terminal:

```bash
python3 -c "import json; d = json.load(open('data/vectorstore/file_search_stores.json')); print(d['rights']); print(d['specs'])"
```

### Step 4. Google OAuth client

1. Google Cloud Console → **APIs & Services** → **Credentials** → your OAuth client → **Authorized redirect URIs**: add `https://<your-domain>/oauth2callback`. Keep the localhost one for local dev.
2. **OAuth consent screen**: while it says **Testing**, only listed test users can sign in. For LinkedIn visitors, set it to **In production**. I believe the `openid`, `email` and `profile` scopes don't need Google verification, but I haven't confirmed that. Check the console's message.

### Step 5. Smoke test

```bash
curl https://<your-domain>/_stcore/health
```

It should print `ok`. Then:
1. Sign in with Google. Send `hi`. The sidebar bar should go above 0.
2. In Upstash's Data Browser or `redis-cli`, check that `fa:tokens:user:<your sub>:<today UTC>` and `fa:tokens:global:<today UTC>` exist.
3. Ask one RAG question (for example EU261 delay compensation) and check the answer has citations. That checks the store-id variables.
4. Limit test: set `USER_DAILY_TOKEN_LIMIT=1` and redeploy. The second message should show the quota message. Set it back.
5. Redeploy once more and check your old chat is still in the sidebar. That checks the `/data` volume.

### Step 6. Before the LinkedIn post

- Set provider-side spend limits as a second guard: an OpenAI project budget, and a Google Cloud billing budget alert for the Gemini key.
- Decide on the FlightAware and Tavily quotas (risk 1).

## 3. Risks and limits

1. **Only LLM tokens are limited.** FlightAware AeroAPI, Tavily, and OpenSky calls are not counted. A visitor can use them until their token budget runs out. Each turn also uses supervisor tokens, so the token budget caps turns indirectly. I have not measured how many turns 50,000 tokens allows.
2. **Any Google account can sign in.** Each new account gets its own 50,000. `GLOBAL_DAILY_TOKEN_LIMIT` is the real cap on spend.
3. **One turn can go past the limit.** The check is before the turn and the count after it. Two tabs sending at once can both pass the check.
4. **Estimates.** Mem0 add is estimated (Mem0's extraction prompt plus the turn text). Mem0 search embeddings are not counted. Any call with no provider counts uses `len(text) // 4`.
5. **Docker image is untested.** It was never built locally. If `pip install` fails on Railway, read the build log first. The likely suspects are the `mem0ai` / `qdrant-client` dependencies.
6. **LangSmith tracing** sends each visitor's prompt and Google `user_id` (as a tag) to LangSmith. Leave `LANGCHAIN_TRACING_V2` unset if you don't want that for public traffic.
7. **The container runs as root.** That keeps the Railway volume writable. Railway documents `RAILWAY_RUN_UID=0` as the fix for non-root images, so switching to a non-root user later is possible.
8. **Redeploys have a short downtime.** Railway does not overlap deploys for a service with a volume. That also keeps two processes off the Qdrant lock.
9. **`railway.toml` is deprecated.** Railway's config-as-code page says these files keep working until 2027-01-01 and recommends Infrastructure as Code. After that date, set the healthcheck path in the dashboard.
10. **An old eval CSV is already in git.** `Routing_Supervisor_Test-20d2bf97.csv` was committed before this branch. `.gitignore` now blocks new ones, but this one stays in history. Decide whether to `git rm --cached` it before making the repo public.
11. **Branch base.** The branch starts from local `main` (`a27856b`). I couldn't `git fetch` (no SSH key in my shell), so check `main` is up to date with `origin/main`.

## 4. Review order

1. `src/paths.py`: check the default paths equal the old ones (project folder).
2. `src/db/token_limiter.py`: check the fail-closed branch in `check_budget`, and the `MULTI/EXEC` in `record_usage`.
3. `src/token_usage.py`: check `usage_from_llm_result` and `usage_from_genai_response` (which fields are added), and `register_configure_hook`.
4. `src/tools/rag_search.py`: check the override comes before the file read, and `record_genai_usage` sits right after `generate_content`.
5. `src/graph/nodes.py`: check the diff is only the imports, the Mem0 path line, `record_mem0_add_usage`, and `copy_context().run`.
6. `scripts/entrypoint.sh`, `Dockerfile`, `railway.toml`: check the `[auth]` keys and the Streamlit flags.
7. `app.py`: check the budget check sits above the thread-row write, and the `finally` after `except Exception`.
