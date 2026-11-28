# Troubleshooting

| Symptom | Cause | Fix |
|---|---|---|
| Settings shows "Server reachable: no" | Ollama not running, or wrong `LLM_BASE_URL` | Start the Ollama app or `ollama serve`; check `http://localhost:11434/api/version` |
| "Model 'qwen3:4b' is not available … Run: ollama pull qwen3:4b" | model not pulled / name typo | `ollama pull qwen3:4b`; `ollama list` |
| LLM-mode run fails immediately with "model not usable" | preflight health check failed | as above; or choose Deterministic mode for that run |
| "Ollama did not respond within …s" | slow CPU inference | raise `LLM_TIMEOUT_S` (e.g. 600); keep `LLM_THINK=false`; close other heavy apps |
| Run "Timed out after 1800s" | whole run too long | raise `RESEARCH_TIMEOUT_S`; reduce `DEFAULT_TOP_K`, `ANALYST_EVIDENCE_PER_TASK` or `RESEARCHER_LLM_ROUNDS` |
| "token repeat limit reached" | generic JSON mode with qwen3 | already avoided: agents send a JSON Schema; only custom code calling `complete_json` without `schema=` can hit it |
| "model runner has unexpectedly stopped" | Ollama runner crash (memory/transient) | retried once automatically; if repeated, lower `LLM_NUM_CTX` (e.g. 4096) or free RAM |
| A stage shows "LLM failed → rule-based" | invalid LLM output for that stage | see the Agent Monitor event for the reason; the stage's deterministic result was used |
| Backend refuses to start: "Unsupported LLM_PROVIDER" / "requires LLM_MODEL" | invalid `.env` | use `ollama`, `anthropic` or `openai`; set `LLM_MODEL`; hosted providers need `LLM_API_KEY` |
| Upload rejected: "No extractable text" | scanned PDF | OCR is not supported; use a text PDF |
| Docker backend cannot reach Ollama | `localhost` inside a container is the container | set `LLM_BASE_URL=http://host.docker.internal:11434` (compose already maps host-gateway) |
| History empty after restart | different `DATA_DIR` | runs live in `DATA_DIR/consultrag.db`; use the same path |
| Windows PowerShell: venv activation blocked | execution policy | `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` |
