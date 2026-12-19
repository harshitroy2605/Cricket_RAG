# Phase 7: Serving and going live (progress tracker + runbook)

**Status:** 🟡 In progress
**Goal:** the rules assistant answers on WhatsApp from Azure; anyone can message it once Meta approves a real number (D17, D18).

## Checklist
- [x] FastAPI service `third_umpire.app.main`: `/health`, `/ask` (API key), `/webhook` GET (Meta verification) and POST (signature-checked; reply sent in the background)
- [x] Guards: per-user limit (10 answers/hour), daily answer cap (`TU_DAILY_ANSWER_CAP`, default 60 of Groq's 100/day; the rest is left for evaluation), Groq 429 -> polite "busy" reply, duplicate webhook deliveries answered once, greetings and non-text messages answered without an LLM call
- [x] Privacy: phone numbers never logged (hashed), help message says questions are stored without the number
- [x] Index without a server: `scripts/export_index.py` copies the dense vectors to `data/index/`, read with Qdrant's on-disk mode (`TU_QDRANT_PATH`); filtered search checked in this mode
- [x] Dockerfile: runtime dependencies only, embedding model downloaded at build time, model warmed at start-up; 8 offline service tests
- [ ] User machine: export index, build image, run locally, `/health` and `/ask`
- [ ] Docker Hub private repository (free) and push
- [ ] Azure Container Apps (scale to zero, 0.5 vCPU / 1 GiB to start; memory measured after deploy)
- [ ] Meta app, test number, webhook, permanent (system user) token
- [ ] Public number registration and Meta business checks (days, outside our control)

## Decisions
| # | Decision | Reason |
|---|---|---|
| P7-1 | No Qdrant server in production: the index (1,859 dense vectors) ships inside the image and is read with Qdrant's on-disk mode | One container that can scale to zero; nothing else to run or pay for |
| P7-2 | Image in a private Docker Hub repository, not Azure Container Registry | Docker Hub allows a free private repository; ACR has no free tier and the image holds ICC rule text, so it should not be public |
| P7-3 | Reply in the background after returning 200 to Meta; remember message ids | Meta expects a fast acknowledgement and re-sends webhooks it believes failed, e.g. during a cold start |
| P7-4 | Answers per day capped below Groq's limit (60 of 100) | Measured limit is 100 requests/day per model on this account (Phase 6); evaluation needs the rest |

## Runbook (one-line PowerShell commands; values in <> are yours)
Local: `uv sync; docker compose up -d qdrant; uv run python scripts/export_index.py; docker build -t third-umpire .; docker run --rm --env-file .env -p 8000:8000 third-umpire`
Check: `curl.exe http://localhost:8000/health` and `curl.exe -X POST http://localhost:8000/ask -H "Content-Type: application/json" -H "X-API-Key: <TU_API_KEY>" -d '{\"question\": \"How many overs can a bowler bowl in a T20I?\"}'`
