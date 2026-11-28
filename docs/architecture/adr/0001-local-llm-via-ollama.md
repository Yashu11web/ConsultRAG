# ADR-0001 — Local LLM through Ollama's native API
**Context.** Mode B needs a generative model. There is no paid API key, the target machine is a 16 GB Windows laptop with integrated graphics, and documents should stay local.
**Decision.** Add `OllamaProvider` to the existing provider layer, calling `POST /api/chat` with `httpx`, with `qwen3:4b` as the default model. No key and no Authorization header. Usage is read from `prompt_eval_count`/`eval_count`. Health = `GET /api/version` + `POST /api/show`.
**Alternatives.**
* Ollama's OpenAI-compatible `/v1` through the existing provider: loses `format` schemas, `num_ctx`, `think` and `done_reason`.
* `ollama` Python SDK or LangChain `ChatOllama`: extra dependencies for a few HTTP calls, and harder to mock.
* llama.cpp server or vLLM: more setup for users.
* A hosted API: costs money, needs a key, and documents leave the machine.

**Consequences.** Runs take minutes on CPU. Model quality is that of a 4B model, which is why every LLM output is validated and checked. Hosted providers remain optional.
