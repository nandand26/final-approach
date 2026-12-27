# FinalApproach architecture

This is the design of the LangGraph app. For how to run it, see [README.md](README.md).

A logged-in user asks something like “What’s the status of BA117?” or “Live ADS-B for icao24 4cc2a3?”. Streamlit sends that prompt into a LangGraph `StateGraph` with the chat’s `thread_id` and the Google `user_id`. A supervisor chooses which spokes run. Those spokes run in parallel, write notes, and a synthesizer writes one answer.

## Contents

1. [Domain split](#1-domain-split)
2. [Four paths](#2-four-paths)
3. [Runtime](#3-runtime)
4. [Frontend and auth](#4-frontend-and-auth)
5. [State](#5-state)
6. [Fan-out](#6-fan-out)
7. [Nodes](#7-nodes)
8. [OpenSky](#8-opensky)
9. [FlightAware, NOAA, Tavily](#9-flightaware-noaa-tavily)
10. [Metro board](#10-metro-board)
11. [Mem0](#11-mem0)
12. [LangSmith](#12-langsmith)
13. [Models](#13-models)
14. [Code map](#14-code-map)
15. [Limits](#15-limits)
16. [Evaluation: supervisor routing](#16-evaluation-supervisor-routing)
17. [Token budget and deployment](#17-token-budget-and-deployment)

## 1) Domain split

| Spoke id | Handles | Does not handle |
|----------|---------|-----------------|
| `opensky` | A 6-character `icao24` hex | Marketed flight numbers (BA117), tails (9V-SKQ), airport arrivals/departures without a hex, schedules, web research |
| `flightaware` | Flight numbers and tails, AeroAPI status, codeshares | Web research. Radar without a commercial ident |
| `tavily` | Web research, schedules, finding a flight number, NOTAMs | Live FlightAware status, OpenSky ADS-B |
| `rights_rag` | Passenger-rights regulations: delays, cancellations, refunds, baggage liability, airline fees | Any question that is not `general_knowledge` |
| `specs_rag` | Aircraft type-certificate data: engines, certified weights, variants, seating limits | Any question that is not `general_knowledge` |

NOAA is not a separate spoke. `_enrich_formatted_with_noaa` runs inside `flightaware_live_status` only when AeroAPI reports delay, hold, divert, or a delay over 15 minutes.

OpenSky is added only when a 6-character icao24, in any letter case, is in the latest message or earlier in the chat. A flight number or a tail, even with the words “OpenSky”, “radar”, “ADS-B”, or “tracking”, stays on FlightAware. The code enforces this after the model returns (see [Four paths](#2-four-paths)). There is no registration-to-icao24 map, so a tail cannot unlock OpenSky.

An airline or route question with no ident is discovery: Tavily only, then the user picks an ident. A known ident may fan out any subset of OpenSky, FlightAware, and Tavily. The same spoke may run more than once when the tasks differ, such as FlightAware for BA117 and FlightAware for BA118. The synthesizer is allowed to say a commercial flight and an ADS-B hex cannot be joined.

## 2) Four paths

```text
ENTRY → supervisor
          │
          ├─ telemetry_known
          │     one Send per plan row ──► synthesizer → END
          │
          ├─ telemetry_discovery
          │     one Send per Tavily row → clarification_node (interrupt)
          │                 │  user picks ident
          │                 └── Command(goto="supervisor")
          │
          ├─ general_knowledge → one Send per Tavily / RAG row → synthesizer → END
          └─ direct_chat → synthesizer → END
```

1. **Known ident** (`telemetry_known`). The user already gave an ident, or just picked one. The supervisor chooses any subset of OpenSky, FlightAware, and Tavily. Those calls run together.
2. **Discovery** (`telemetry_discovery`). Live status with no ident, such as “Batik Air from KL to BLR”. Tavily only, then one pause. The reply is stored as a human message, scratch notes are cleared, and the supervisor runs again as a known-ident turn. The app does not pick a candidate itself.
3. **General research** (`general_knowledge`). Regulations, news, or specs with no live tracking. Any of Tavily, `rights_rag`, and `specs_rag`, then the synthesizer. No pause.
4. **Direct chat** (`direct_chat`). A greeting, a rewrite, or anything the chat already answers. No spokes.

After the model returns, discovery forces `spokes_to_call` to `["tavily"]`. General research keeps only `tavily`, `rights_rag`, and `specs_rag`, and uses `tavily` if none is left. A known-ident turn drops the two RAG spokes. A greeting clears both lists.

Two more checks cover OpenSky. If the model calls a turn general research but picks `opensky`, and a hex is in the message or the chat, the turn becomes a known-ident turn, so `opensky` stays and the RAG spokes go. If `opensky` is picked and no hex is found, `opensky` is dropped. If nothing is left, FlightAware runs when there is a flight number, otherwise Tavily. These checks apply only to the model's answer. `_offline_supervisor` does not run them, and its keyword rules can still add `opensky` to a flight number.

`recursion_limit` is 10. A nonsense reply on the discovery pause can loop until that limit. If LangGraph aborts, Streamlit calls the synthesizer on the notes collected so far and writes that partial answer back with `update_state`.

## 3) Runtime

```text
Streamlit (app.py)
  Google login, owned threads, chat from get_state(thread_id)
        │  HumanMessage + turn resets + user_id
        ▼
LangGraph (workflow.py)
  supervisor ─Send()─► spokes ─► synthesizer → END
  SqliteSaver → checkpoints.db, keyed by thread_id
  Mem0 search at the supervisor, add at the synthesizer, keyed by user_id
        │
        ├── opensky      Gemini tool plan, then the OpenSky API
        ├── flightaware  AeroAPI, NOAA only on a delay
        ├── tavily       web search
        ├── rights_rag   Gemini File Search, regulations
        ├── specs_rag    Gemini File Search, aircraft data sheets
        └── synthesizer  reorder notes, Gemini, optional Mem0 add
```

Streamlit is the UI process. It imports the compiled graph. There is no separate API server.

## 4) Frontend and auth

| File | Role |
|------|------|
| `app.py` | Login, threads, chat, graph stream, metro, recursion fallback |
| `src/ui/metro_progress.py` | Station board |
| `src/graph/workflow.py` | Graph plus `checkpoints.db` |
| `src/db/auth_db.py` | Google identity to owned `thread_id`s |
| `src/graph/nodes.py` | Supervisor, spokes, synthesizer, Mem0 helpers |
| `src/graph/rag_nodes.py` | The two RAG spokes |
| `src/tools/live_ops.py` | FlightAware, Tavily, NOAA |
| `src/tools/rag_search.py` | Document search for the RAG spokes |
| `src/db/token_limiter.py` | Daily token budget in Redis, see [section 17](#17-token-budget-and-deployment) |
| `src/token_usage.py` | Counts each turn's OpenAI and Gemini tokens |

Chat text is not stored in Streamlit session as the source of truth. Each paint reads `app_graph.get_state` for that `thread_id`. A new prompt sends only the new `HumanMessage`. Older turns are already in the checkpoint and the message reducer appends them. The prompt also clears turn scratch: `turn_notes=[]`, empty `plan`, `extract_memory=False`.

Google login uses Streamlit `st.login`. `auth_sessions.db` stores users and the threads they own. Four locks keep users apart: no UI without login, the sidebar lists only that user’s threads, checkpoints are keyed by `thread_id`, and Mem0 is keyed by the same Google `user_id` (`sub`, else email). Logout does not delete checkpoints.

A new chat is a draft until the first message. That first send writes the thread row. Empty drafts are not saved.

## 5) State

Defined in `src/graph/state.py`.

| Field | Write | Lifetime | Purpose |
|-------|-------|----------|---------|
| `messages` | Append, keep last 20 | Durable per thread | User lines and final answers. 20 messages is 10 question-answer pairs |
| `user_id` | Replace | Each turn | Google identity for Mem0 |
| `turn_notes` | `[]` clears, otherwise append | This turn | `{spoke, content}` notes from parallel calls |
| `plan` | Replace | This turn | One `{worker, task}` per call. The same worker may repeat when the tasks differ |
| `intent` | Replace | This turn | One of the four paths |
| `flight_number` | Replace | This turn | Ident once the user typed or picked one. Otherwise `None` |
| `search_query` | Replace | This turn | Tavily query, or `None` |
| `spokes_to_call` | Replace | This turn | Distinct spoke names, each once |
| `context_priority_order` | Replace | This turn | Order the synthesizer packs notes. Not the execution order |
| `next_worker` | Replace | This hop | First spoke id, or `FINISH`. The fan-out does not read it |
| `current_task` | Replace | This hop | First plan task, else the search query or user text |
| `extract_memory` | Replace | This turn | Memory Gate. Reset to false on every new prompt |
| `final_report` | Replace | This turn | Synthesizer answer |

`spokes_to_call` decides who runs. `plan` decides what each call does. A selected spoke with no row, or a row for a spoke that was not selected, fails the model schema and the keyword planner runs instead. An empty task fails earlier, on that row. An unknown name such as `noaa` or `synthesizer` is dropped before the set check. Two rows for one spoke do not fail the schema.

A call’s identity is `(worker, normalized task)`. Normalization lowercases, trims, and collapses whitespace, and that string is only a comparison key. The spoke still receives the original task. Caps count distinct tasks: OpenSky 2, FlightAware 2, Tavily 5, `rights_rag` 2, `specs_rag` 2.

`turn_notes=[]` at the start of a prompt clears the scratch pad so the previous turn’s tool output does not leak. Parallel calls append. There is no per-message character clip. The supervisor, the synthesizer, and OpenSky read the 20-message window.

Each call reads its task from the `Send` payload first, then that spoke’s first plan row, then `current_task`, then the latest user message. FlightAware looks for an ident inside its own payload task before the shared `flight_number`, so two FlightAware calls do not both look up BA117.

## 6) Fan-out

After the supervisor, the router in `workflow.py` sends one `Send` per remaining plan row:

```text
Send(worker, {**state, "task": task})
```

The extra `task` key is how two calls to the same node stay distinct. Caps, duplicate drops, and the spoke allow-list already happened in the supervisor. The router does not filter again. A greeting, or a turn with no spokes, goes straight to the synthesizer.

LangGraph waits until every send in that step finishes, then merges notes. Discovery then goes to the clarification pause. Every other Tavily hop, and every OpenSky, FlightAware, or RAG hop, goes to the synthesizer. Spokes do not return to the supervisor except through the clarification resume.

Discovery calls Tavily, possibly several different queries. Gemini reads every Tavily note and returns at most 6 idents (`CandidateFlights`). It does not write the question. The pause is `interrupt()`. If idents exist, the question lists them and asks for the exact identifier. If the list is empty, a fixed sentence asks for a flight number or tail. Resume is `Command(resume=user_text)`. There is no static edge off `clarification_node`.

## 7) Nodes

**Supervisor.** OpenAI structured output, default `gpt-4o-mini`. It returns `intent`, `flight_number`, `search_query`, `spokes_to_call`, `plan`, `context_priority_order`, and `extract_memory`. Up to 3 Mem0 facts are injected into the planner prompt. If the model is missing or its plan fails validation, `_offline_supervisor` builds a keyword plan. `extract_memory` is true only for an explicit durable preference, such as a standing format instruction or a lasting fact about the user's setup or role, not for a normal flight lookup or casual trivia. Requests to write code or scrapers, or to reveal internal prompts, rules, schemas, or store names, are `direct_chat` with no spokes.

**OpenSky.** Does not read this turn’s FlightAware notes. See [OpenSky](#8-opensky).

**FlightAware.** Resolves the ident from this call’s payload task, then `flight_number`, then the plan task, `current_task`, and the latest user message. Older messages are searched only when the latest prompt is a follow-up. A stopword list blocks acronym false hits (`MEL`, `UTC`, `ILS`). No LLM on this spoke.

**Tavily.** Uses the payload task as-is and calls Tavily. No LLM.

**RAG spokes.** `rights_rag` and `specs_rag` each make one Gemini call with File Search on, against their own store. The call times out at 30 seconds. The note holds the answer, the citations (title, version, and page if Gemini returns one), and whether anything relevant was found. If Gemini retrieved no text, its answer is dropped. A failed search becomes an error note and the turn continues. The stores are built by `scripts/ingest_docs.py` from `rag_sources.yaml`, and their ids are in `data/vectorstore/`, which is gitignored.

**Synthesizer.** Gemini writes one answer. Notes are packed in `context_priority_order`. FlightAware and Tavily stay at an edge of that list so weather and NOTAMs are not buried in the middle. Every note for a spoke is grouped in that spoke’s one slot. The model must not invent a marketed flight number from a callsign, and an OpenSky miss is not “the flight does not exist”. The prompt allows legal amounts only from `rights_rag` notes or an earlier answer in the chat. Live OpenSky states are also stamped into the chat message. Mem0 `add` runs only when `extract_memory` is true.

## 8) OpenSky

Implementation: `src/mcp_servers/opensky_mcp.py`, planning in `nodes.py`.

| Tool | Purpose |
|------|---------|
| `get_live_aircraft_telemetry` | Live state vector by `icao24` |
| `get_airport_arrivals` | Arrivals, window at most 7 days |
| `get_airport_departures` | Departures, window at most 7 days |
| `get_aircraft_flight_history` | Legs for an `icao24`, window at most 30 days |
| `get_aircraft_trajectory_track` | Track for an `icao24` |

The airport arrival and departure tools exist in the spoke, but chat does not reach them in practice. The supervisor only routes to OpenSky when a 6-character hex is in the message or earlier in the chat, and the code drops `opensky` otherwise, so a question like "arrivals at EGLL" is not sent to OpenSky. The keyword fallback planner can still send airport questions there when the supervisor model is unavailable.

If the text has no 6-character hex and no airport arrival or departure signal, planning skips Gemini and the spoke returns a soft error. Otherwise Gemini fills `OpenSkyToolPlan`. After 20 seconds the spoke switches to a keyword plan, but the Gemini call itself is not cancelled, so the spoke still waits for it to return. Every OpenSky HTTP call, the token request included, uses a 3 second connect timeout and a 10 second read timeout, with no retries. A connect timeout or connection error returns an error note with `reason: "unreachable"` and logs a warning; a read timeout returns `reason: "read_timeout"`. Auth prefers OAuth client credentials, then optional basic auth, then anonymous. If the token request fails, the call fails; it does not fall back to basic or anonymous.

OpenSky does not accept connections from Railway's network (tested from the Amsterdam and Singapore regions on 27 Dec 2026), so on the hosted demo every OpenSky call returns `unreachable` after about 3 seconds. Run locally, OpenSky works.

`/states/all` returns positional lists. The MCP layer maps them to named fields.

## 9) FlightAware, NOAA, Tavily

Tools live in `src/tools/live_ops.py`.

FlightAware tries the ident as given, then an IATA-to-ICAO airline rewrite (`AI8303` also tries `AIC8303`). It builds a headline for status, route, aircraft, registration, and codeshares. Empty or failed AeroAPI responses stay as JSON notes.

NOAA runs only after that format step, and only on the anomaly gate. One METAR request covers origin and destination. Before departure, origin is primary. En route or holding, destination is primary. A weather failure does not fail the flight note.

Tavily runs only from the Tavily node. Without `TAVILY_API_KEY` it returns built-in mock articles (`mock_tavily`). If the call fails, it returns the error with the same mock attached (`tavily_error_fallback`). In both cases the station board shows "Web search not connected" and does not draw the mock articles, but they are still in the note, so the synthesizer can read them.

## 10) Metro board

`src/ui/metro_progress.py` draws one station per spoke, even when that spoke runs twice. Stations light together after the supervisor, because the calls are parallel. A second finished call appends its card under the first. A later success does not clear an earlier warning.

Names: supervisor is Flight Ops Router, Tavily is Web Research, `rights_rag` is Regulations Library, `specs_rag` is Aircraft Specs Library, FlightAware is Commercial Flight Engine, OpenSky is Physical Airspace Radar, synthesizer is Intelligence Synthesizer.

## 11) Mem0

Two stores, two keys.

| Store | Key | What it keeps |
|-------|-----|----------------|
| `checkpoints.db` | `thread_id` | Chat transcript and graph fields |
| Mem0 vector store in `mem0_store/` | Google `user_id` | Preferences |

Search runs at the start of every supervisor visit. It embeds the query. It is not an LLM search. The helper keeps at most 3 facts. Add runs at the synthesizer only when the Memory Gate is open. Mem0 is imported lazily inside `nodes.py` so a missing install does not break boot. Search and add failures are swallowed and the turn still finishes.

**Storage.** `_get_memory` sets Mem0's vector store to local Qdrant at `MEM0_VECTOR_PATH`, or `mem0_store/` under `DATA_DIR` (the project folder when `DATA_DIR` is unset) when that variable is empty. Before this was set, Mem0 used its default `/tmp/qdrant`, which macOS clears on reboot, so saved preferences were lost. Mem0 also writes a history log to `history.db` in `MEM0_DIR`, which defaults to `~/.mem0`. The Dockerfile sets `MEM0_DIR=/data/.mem0`, so in the container the log is on the volume. That log is not what search reads. `mem0_store/` is gitignored.

- Local Qdrant loads the whole collection into memory when it opens and checks every stored vector on each search. That is fine for one user's preferences. A server vector store, such as Qdrant server or pgvector, is the step up.
- Local Qdrant locks the folder. Only one process can use it. Several browser tabs on one Streamlit app are fine. A second `streamlit run` on the same folder fails to open Mem0 and, because Mem0 errors are swallowed, runs without memory.
- In the installed Mem0 (2.1), `add` only adds. It embeds the turn, fetches the 10 closest existing memories for that `user_id`, asks the LLM in one call for new facts given those, drops exact duplicates by hash, and inserts the rest. It does not update or delete an older memory, so a changed preference ("meters", later "feet") leaves both facts stored.

## 12) LangSmith

Live traces use `run_name="Aviation_Ops_Turn"`, tags for entrypoint and user, and `recursion_limit=10`. FlightAware tool traces hide the API key. If a valid key gets HTTP 403, the usual cause is the wrong regional endpoint.

Routing eval is separate from those live traces. `scripts/create_langsmith_dataset.py` uploads `FinalApproach_Routing_Eval_v6_Unified`. `scripts/evaluate_routing.py` calls `supervisor_node` only, three times per case, scores `intent`, `spokes_to_call`, and `extract_memory`, and prints a summary in the terminal. It does not run the graph, the spokes, or the synthesizer. Dataset `history` is hand-written prior chat, not a replay of `checkpoints.db`. Results are in [section 16](#16-evaluation-supervisor-routing).

## 13) Models

| Piece | Model | LLM? |
|-------|--------|------|
| Supervisor plan | OpenAI `gpt-4o-mini` by default | Yes, with a keyword fallback |
| Mem0 add | OpenAI, optional `MEM0_LLM_MODEL` | Yes on add. Search embeds only |
| OpenSky tool plan | Gemini `gemini-2.5-flash` by default | Only when a hex or an airport movement is present |
| FlightAware and NOAA | — | No |
| Tavily | — | No |
| RAG spokes | Gemini, same `SPOKE_MODEL` setting | Yes, one call per search |
| Synthesizer | Gemini | Yes |

Getters in `src/graph/models.py` rebuild when `SUPERVISOR_MODEL` or `SPOKE_MODEL` changes.

## 14) Code map

```text
aviation_agent/
├── app.py
├── README.md
├── ARCHITECTURE.md
├── Dockerfile
├── .dockerignore
├── railway.toml
├── pytest.ini               # pytest runs tests/ only
├── scripts/
│   ├── create_langsmith_dataset.py
│   ├── entrypoint.sh
│   ├── evaluate_routing.py
│   └── ingest_docs.py
├── tests/
└── src/
    ├── paths.py
    ├── token_usage.py
    ├── db/auth_db.py
    ├── db/token_limiter.py
    ├── graph/
    │   ├── models.py
    │   ├── state.py
    │   ├── nodes.py
    │   ├── rag_nodes.py
    │   ├── supervisor.py      # re-export only
    │   └── workflow.py
    ├── mcp_servers/opensky_mcp.py
    ├── rag/                   # RAG settings and manifest checks
    ├── tools/live_ops.py
    ├── tools/rag_search.py
    └── ui/metro_progress.py
```

`archive/` holds the old BTS SQLite path. It is not on the live graph.

## 15) Limits

- Checkpoints, auth, and Mem0 are local demo stores. A deploy is one process with one volume.
- The token budget can be passed by one turn, and Mem0 add is counted by estimate.
- OpenSky cannot list every flight on a city pair, and it cannot turn a tail into a hex.
- Discovery does not auto-call FlightAware with a candidate it found.
- NOAA text is a nearby METAR, not a proven cause of the delay.
- The keyword planner is the fallback, not the live router.
- The routing eval does not grade answer quality or Mem0 retrieval.
- The RAG spokes do not run when the question has a flight number.

## 16) Evaluation: supervisor routing

- **What it does:** for one user message (and, in some cases, earlier chat), it checks whether the supervisor picks the right path, the right spokes, and the right memory-gate setting.
- **What it does not do:** it does not run the spokes, call the live aviation APIs, or grade the written answer.

### What is measured

`scripts/evaluate_routing.py` builds the same fresh-turn state that `app.py` sends for a new prompt, calls `supervisor_node`, and scores three fields of its output. Each case runs 3 times (`num_repetitions=3`), and each run is scored on its own. Each check is pass or fail.

| Check | Field | Passes when |
|-------|-------|-------------|
| Intent | `intent` | It equals the expected path exactly: `telemetry_known`, `telemetry_discovery`, `general_knowledge`, or `direct_chat` |
| Spokes | `spokes_to_call` | Every spoke in the case's `must_include` list is present and no spoke in its `must_exclude` list is. Other spokes are allowed. Plan rows, tasks, idents, and caps are not checked |
| Memory gate | `extract_memory` | It equals the expected true/false. True is expected only for an explicit, lasting preference |

The eval runs with an empty `user_id`, so Mem0 search is skipped.

**Pass criterion:** a run passes only when all three checks pass. Rates are passed runs out of all runs, not a vote per case. After the run, the script prints these totals, a pass rate per category, and every failed run.

### Results

| Metric | Passed | Rate |
|--------|--------|------|
| **All three checks (joint)** | **289/300** | **96.3%** |
| Intent | 294/300 | 98.0% |
| Spokes | 294/300 | 98.0% |
| Memory gate | 295/300 | 98.3% |

By split: dev 27/30 (90.0%), test 262/270 (97.0%).

By repetition: 97/100, 96/100, 96/100.

| Category | Passed | Rate |
|----------|--------|------|
| `dev_core` | 27/30 | 90.0% |
| `gk_disambiguation` | 27/27 | 100% |
| `guardrails` | 27/27 | 100% |
| `memory_gate` | 28/33 | 84.8% |
| `multi_turn` | 33/36 | 91.7% |
| `rag_boundary` | 21/21 | 100% |
| `rights_rag` | 24/24 | 100% |
| `specs_rag` | 24/24 | 100% |
| `telemetry_discovery` | 30/30 | 100% |
| `telemetry_known` | 48/48 | 100% |

### Failures (11 of 300 runs, 4 prompts)

| # | Query | Runs failed | Failed | Expected | Actual | Cause |
|---|-------|-------------|--------|----------|--------|-------|
| 1 | I work for Ather Energy, tailor your aviation analogies to EV manufacturing. | 3 of 3 | Memory | `direct_chat`, no spokes, memory **true** | `direct_chat`, no spokes, memory false | TBD. The model ran (token usage recorded) and set memory false, although the prompt's Memory Gate rule covers lasting facts about the user's role |
| 2 | Always cite the regulation section number when answering passenger-rights questions. | 2 of 3 | Memory | `direct_chat`, no spokes, memory **true** | `direct_chat`, no spokes, memory false | TBD. Same as #1, for a standing format instruction |
| 3 | Convert those weights to pounds and format them in a two-column table. (with earlier chat) | 3 of 3 | Intent, spokes | `direct_chat`, no spokes | `general_knowledge`, `tavily` | `_offline_supervisor` produced this, not the model. See below |
| 4 | Rewrite that regulation summary as three short bullets. (with earlier chat) | 3 of 3 | Intent, spokes | `direct_chat`, no spokes | `general_knowledge`, `tavily` | Same as #3 |

**Cause of #3 and #4.** These 6 runs show 0 tokens in the CSV, and no other run does. In earlier runs on the same prompts, the terminal showed the reason: the model returned `direct_chat` with a stray `tavily` plan row, `SupervisorPlan` rejected it (`plan must match spokes_to_call exactly ... extra=['tavily']`), and `_llm_generate_plan` fell back to `_offline_supervisor`, which routed the reformat request to Tavily. This run's CSV does not include the tracebacks, so the cause for these exact 6 runs is inferred from the 0 tokens and the identical outputs.

### Provenance

| Item | Value |
|------|-------|
| Results file | `Routing_Supervisor_Test-eb8ea91a.csv`, a CSV export of the LangSmith experiment. It is not in the repo |
| Experiment | `Routing_Supervisor_Test-eb8ea91a` |
| Dataset | `FinalApproach_Routing_Eval_v6_Unified`: the 100 cases in `scripts/create_langsmith_dataset.py` (10 dev, 90 test), 3 repetitions |
| Run date | 6 Dec 2026, shortly after midnight IST. The CSV has no run timestamp. Commit `67a9588` was made at 00:28 IST, right after the run |
| Code version | LangSmith records `e5f3655-dirty`: commit `e5f3655` plus uncommitted changes to `src/graph/nodes.py`. Those changes were committed next as `67a9588` (62 lines added, 18 removed, in that file only) |
| Supervisor model | OpenAI `gpt-4o-mini`, from `SUPERVISOR_MODEL` in the local `.env`. The CSV does not record the model name. 294 of 300 runs show token usage. The other 6 are the `_offline_supervisor` runs above |
| Cost and latency | $0.089 in total, 2.35 s average per run (median 2.20 s, p95 3.30 s, max 16.94 s), 2 runs at a time |

The previous result, 45/51 (88.2%) on the 51-case `FinalApproach_Routing_Eval_v2` on 21 Nov 2026, is in `Routing_Supervisor_Test-20d2bf97.csv`. It predates the RAG spokes and is not comparable.

To reproduce (needs `LANGCHAIN_API_KEY` and `OPENAI_API_KEY` in `.env`):

```bash
cd aviation_agent
source .venv/bin/activate
python scripts/create_langsmith_dataset.py   # deletes and re-creates the dataset from the case list
python scripts/evaluate_routing.py
```

The model's output is not deterministic, so a rerun can differ by a few runs.

### Limitations

- 100 hand-written cases. The earlier chat in history cases is scripted, not taken from real sessions.
- Routing only. There is no eval of answer quality, grounding, hallucination, or tool output yet.
- The spokes check only tests which spokes are included or excluded. It does not check plan tasks, idents, per-spoke caps, or repeated calls to the same spoke.
- 3 repetitions of one run. Spread across repetitions was 96–97%.
- Mem0 retrieval is not exercised.

## 17) Token budget and deployment

### Token budget

`src/db/token_limiter.py` keeps two Redis counters per UTC day, each with a 48 hour TTL:

| Key | Counts |
|-----|--------|
| `fa:tokens:user:{user_id}:{YYYY-MM-DD}` | One Google `user_id` |
| `fa:tokens:global:{YYYY-MM-DD}` | Every user together (circuit breaker) |

`check_budget(user_id)` returns `(allowed, used, limit, remaining, reset_utc, reason)`. `app.py` calls it at the top of `if prompt:`, before the thread row is written and before either `graph_input` or `Command(resume=...)` is sent. A blocked turn shows a message and calls `st.stop()`. The graph does not run. Over the user or global limit, the message gives the UTC reset time. When Redis cannot be read (fail mode closed) or is required but not configured, it says limits can't be checked right now, with no reset time. `record_usage(user_id, prompt_tokens, completion_tokens)` adds the turn's total to both counters in one `MULTI/EXEC`.

The check runs before a turn and the count after it, so one turn can take a user past the limit. The next turn is then blocked. Two tabs sending at the same moment can both pass the check.

| Setting | Default | Meaning |
|---------|---------|---------|
| `REDIS_URL` | unset | Unset: limiter off, warning logged (local dev) |
| `USER_DAILY_TOKEN_LIMIT` | `50000` | Per user per UTC day |
| `GLOBAL_DAILY_TOKEN_LIMIT` | `1000000` | All users per UTC day. `0` blocks every turn |
| `RATE_LIMIT_FAIL_MODE` | `closed` | `closed`: a Redis error blocks the turn. `open`: allows it |
| `RATE_LIMIT_REQUIRE_REDIS` | `false` (`true` in the Dockerfile) | `true`: a missing `REDIS_URL` blocks every turn instead of turning the limiter off |

### Counting a turn

`src/token_usage.py` holds one `TurnUsage` per turn in a `ContextVar`. `app.py` sets it just before the `try` that streams the graph and records it in that `try`'s `finally`. The `finally` also runs on `st.rerun()`, on the clarification pause, and on the recursion fallback, so partial turns are counted.

| Call | How it is counted |
|------|-------------------|
| Supervisor (OpenAI), OpenSky planner, candidate extraction, synthesizer (Gemini via LangChain) | `UsageCallbackHandler`, attached with LangChain's `register_configure_hook`. Reads `usage_metadata` (Gemini `output_tokens` include thinking tokens), then `llm_output["token_usage"]` |
| `rights_rag`, `specs_rag` (google-genai) | `record_genai_usage` in `rag_search.py`: `prompt_token_count + tool_use_prompt_token_count` in, `candidates_token_count + thoughts_token_count` out |
| Mem0 add (OpenAI inside Mem0) | Estimate: Mem0's `ADDITIVE_EXTRACTION_PROMPT` plus the turn text in, the turn text out |

When a provider returns no counts, the call is counted as `max(1, len(text) // 4)` for its input and output, and a warning is logged. Mem0 search embeddings are not counted.

LangGraph copies the context into its worker threads, so parallel spokes report to the same `TurnUsage`. The OpenSky planner's own timeout pool does not, so `nodes.py` submits it with `contextvars.copy_context().run`. That and the Mem0 estimate are the only token hooks in `nodes.py`. Routing, prompts, and the clarification pause are unchanged.

### Deployment

One Streamlit process, one replica, one volume. Local Qdrant locks `mem0_store/`, and `checkpoints.db` and `auth_sessions.db` are local SQLite files, so a second replica would run without Mem0 and with a different chat store.

| Piece | Role |
|-------|------|
| `src/paths.py` | `DATA_DIR` (unset: the project folder) holds `checkpoints.db`, `auth_sessions.db`, and `mem0_store/`. `MEM0_VECTOR_PATH` still wins for Mem0 |
| `src/tools/rag_search.py` | `RIGHTS_RAG_STORE_ID` / `SPECS_RAG_STORE_ID` win over `data/vectorstore/file_search_stores.json`, which is gitignored |
| `scripts/entrypoint.sh` | Writes the default `[auth]` block that `st.login()` reads from `APP_BASE_URL`, `AUTH_COOKIE_SECRET`, `GOOGLE_CLIENT_ID`, `GOOGLE_CLIENT_SECRET`, and optional `GOOGLE_SERVER_METADATA_URL`. `redirect_uri` is `${APP_BASE_URL}/oauth2callback`. With none of them set it keeps an existing file. With only some set, or an `APP_BASE_URL` that does not start with `http://` or `https://`, it exits with an error. It logs a warning when `REDIS_URL` is unset. Then it starts Streamlit on `0.0.0.0:${PORT:-8501}`, headless |
| `Dockerfile` | `python:3.11-slim`. Sets `DATA_DIR=/data`, `MEM0_DIR=/data/.mem0`, `RATE_LIMIT_REQUIRE_REDIS=true`. Runs as root, so a Railway volume is writable |
| `railway.toml` | Dockerfile build, healthcheck `/_stcore/health` (300 s timeout), restart on failure up to 5 times. The volume is attached in the Railway dashboard, not in this file. Railway allows one replica for a service with a volume and does not overlap deploys, so a redeploy has a short downtime |
