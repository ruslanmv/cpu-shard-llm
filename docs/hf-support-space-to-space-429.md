# Draft: Hugging Face support question about Space-to-Space request limits

A draft for the operator to send to Hugging Face support or post on the forum. It has not been sent. Check the dates and Space names before sending, and add the Retry-After value if a later run records it. The earlier runs did not keep that header.

---

**Subject:** What request budget applies to HTTPS calls from one CPU Basic Space to another?

Hello,

We run one language model split by layers across four CPU Basic Spaces. Each Space computes a range of layers. It sends a small binary tensor, 10–40 KiB per decode step, to the next Space over HTTPS at `https://<owner>-<space>.hf.space`. For one generated token, stage 0 calls stage 1, stage 1 calls stage 2, and stage 2 calls stage 3. That is three Space-to-Space requests per token, sent one after another and never in parallel.

**What we observed**

- **December 5.** Smaller models on the same four Spaces sustained about 7 Space-to-Space requests per second for several minutes with no errors.
- **December 6, from about 06:45 UTC.** After one completed request (a few tens of Space-to-Space calls), every later call from one Space to the next got HTTP 429 with an HTML page from the ingress. The receiving Space logged nothing, so the request never reached it. This lasted at least 7 minutes.
- **December 6, 07:13 UTC.** We added a read-scoped user token as `Authorization: Bearer` on every Space-to-Space request. One chain probe passed through all four Spaces. The next request, stage 0 to stage 1, got 429, and every Space-to-Space call failed for at least 9 minutes.
- **During both windows**, requests from outside Hugging Face to the same Spaces kept working.

Spaces: `ruslanmv/cpu-shard-pipe-0`, `-1`, `-2`, `-3` (private, CPU Basic, Docker SDK).

**Questions**

1. Is there a documented rate or volume limit for requests whose source is another Space? Is it per source Space, per target Space, per account, or per IP? Over what window is it counted?
2. Does an authenticated request (user token, or a Space's own token) get a separate or higher budget than an anonymous one?
3. Is the 429 meant to carry a `Retry-After` header we can rely on? Our stages now stop calling the next Space until `Retry-After` has passed, and fall back to 30 s when the header is missing.
4. Is there a supported way for Spaces owned by the same account to talk to each other without passing through the public ingress for every request, such as a private network or an internal hostname?
5. Are authenticated persistent WebSocket connections supported between two private CPU Basic Spaces? The client is a Space that opens `wss://<owner>-<space>.hf.space/...` with `Authorization: Bearer <token>`. If so:
   - What message rate and message size apply on one connection?
   - How long may a connection stay open, and what idle timeout applies?
   - How does the ingress signal a limit on an open connection: a close code, or a 429 on the next upgrade?
   - Does one long-lived connection count as one request against the budget in question 1?
6. If continuous Space-to-Space traffic of about 1–10 small requests per second is outside the intended use of CPU Basic Spaces, what product would you recommend for it?

Thank you.

---

## What changed in the runtime after these observations

The stages now honor the 429 instead of retrying it (see [Recovery and streaming](pipeline.md#recovery-and-streaming)):

- A 429 from the next stage starts a cooldown for that hop. The length is `Retry-After` (seconds or HTTP date), or 30 s if the header is missing, capped at one hour.
- During the cooldown, forward and chain calls to that hop fail at once and send no request. The error goes back upstream as a 429 with the remaining `Retry-After`, so every earlier stage also stops calling.
- The API returns 503 `pipeline_unavailable` with `Retry-After` set to the remaining cooldown. If streaming has already started, it sends an error event with `code: upstream_rate_limited` and no `[DONE]`. It does not replay and does not wait for the chain. `/health` and readiness report the cooldown without probing the next stage.
- To reproduce it locally, use `transport/fake_ingress.py`, a reverse proxy that answers HTML 429 pages once its budget is spent. `TestDownstreamRateLimit` covers it.
