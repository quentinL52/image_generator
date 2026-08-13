# Solle Image Engine

Production text-to-image service for a custom-trained character. Fine-tuned FLUX LoRA, served on autoscaling A100s with an async job API, a per-token quota layer, and a hard monthly budget ceiling.

**Live:** [image-generator-eta-one.vercel.app](https://image-generator-eta-one.vercel.app)

`Python` · `Modal` · `FLUX.1` · `Diffusers` · `PEFT` · `FastAPI` · `CrewAI` · `React 19` · `TypeScript`

---

## What this is

A single character (Solle, a mascot for a Solana community) needed to appear in arbitrary scenes, on demand, at a cost compatible with a side project budget. Off-the-shelf image APIs cannot hold character identity across generations. Prompt engineering alone does not either.

So the pipeline is end to end: train a LoRA on the character, serve it behind an API that survives cold starts and long GPU jobs, and drive it from a multi-agent prompt writer that turns a raw tweet into a scene description.

Three things run in this repo:

1. **Training pipeline.** LoRA fine-tuning of FLUX.1-schnell on A100-80GB, launched from a local script.
2. **Inference API.** Dual-LoRA FLUX.1-dev serving on Modal, async job queue, auth, quotas, cost telemetry.
3. **Prompt agents.** A CrewAI crew that reads a tweet and writes a scene prompt with the character embedded in it.

---

## Architecture

```mermaid
flowchart LR
    subgraph client["Client"]
        FE["React 19 + Vite<br/>(Vercel)"]
    end

    subgraph modal["Modal"]
        API["ApiServer<br/>0.25 vCPU / 256 MB<br/>min_containers=1<br/>always warm"]
        GPU["FluxGenerator<br/>A100 / 32 GB<br/>min_containers=0<br/>scaledown 300s"]
        D1[("jobs-state<br/>modal.Dict")]
        D2[("user-usage<br/>modal.Dict")]
        V1[("flux-model-cache<br/>Volume")]
        V2[("flux-lora-storage<br/>Volume")]
    end

    subgraph agents["Prompt layer"]
        CREW["CrewAI<br/>4 chained tasks"]
    end

    FE -->|"POST /generate"| API
    CREW -->|"scene prompt"| API
    API -->|".spawn()"| GPU
    API <--> D1
    API <--> D2
    GPU --> D1
    GPU --- V1
    GPU --- V2
    FE -->|"GET /status/:id"| API
    FE -->|"GET /image/:id"| API
```

### Request lifecycle

```
POST /generate   -> 202, {job_id}          (returns in ~200ms, GPU spawned in background)
GET  /status/:id -> pending | processing | completed | failed
GET  /image/:id  -> image/jpeg, then the entry is evicted from the Dict
```

---

## Engineering decisions

The interesting part of this project is not the model. It is making a GPU workload behave like a cheap, responsive web service.

### Split the always-on tier from the expensive tier

An A100 kept warm costs money every second. A cold A100 costs 40+ seconds of model loading on the first request.

The API server and the GPU worker are two separate Modal classes. The API server is a 0.25 vCPU / 256 MB container pinned at `min_containers=1`, so HTTP responses are instant and the app never looks dead. The GPU worker sits at `min_containers=0` with a 300 second scaledown window: it is free while idle, and stays warm across a burst of requests.

Cost while nobody is generating: zero GPU seconds. Perceived latency on a cold API hit: unchanged.

### Async job spawn instead of a blocking request

A 25-step FLUX.1-dev generation at 1024x1024 takes several seconds, and cold starts push it well past typical proxy and browser timeouts.

`/generate` calls `.spawn()` on the GPU method and returns a `job_id` immediately. State lives in a `modal.Dict`, the client polls `/status`, then pulls the bytes from `/image`. The image is deleted from the Dict on retrieval so job state does not grow without bound.

This is what lets the frontend show real progress instead of a hung request.

### Two LoRA adapters composed at request time

Character LoRAs trained on a small dataset tend to produce soft, low-detail output. Turning the character weight down fixes sharpness and breaks identity.

Both adapters are loaded once at container start via PEFT (`solle` and `antiblur`), then composed per request with `set_adapters([...], adapter_weights=[req.lora_scale, 1.1])`. Character strength stays a caller-controlled parameter, sharpness is handled by a separate axis. The anti-blur adapter is optional and detected at load time, so the service degrades gracefully if the volume only carries the main LoRA.

### Trigger token normalization

A LoRA only fires when its trigger token is present, and callers do not reliably include it. Naive prepending produces duplicated tokens when they do, which measurably degrades output.

Incoming prompts are normalized before inference: the trigger and its class token are injected only if absent, and injection targets the first occurrence only. Callers write natural prompts, the adapter fires every time.

### Guardrails that make the bill predictable

- **Per-token daily quota** enforced in a `modal.Dict`, returning 429 past the ceiling.
- **Hard GPU timeout** so a hung inference cannot bill for an hour.
- **`/stats` endpoint** exposing month-to-date spend, images generated today, and remaining budget against a fixed cap.
- **VAE slicing and tiling** enabled to cut peak VRAM.
- **Dimensions snapped down to multiples of 64**, since FLUX raises CUDA errors otherwise. Bad input becomes valid input instead of a 500.

---

## Training

LoRA fine-tuning runs on Modal against `ostris/ai-toolkit`, driven entirely from a local script. No notebook, no manual GPU provisioning.

| Setting | Value |
|---|---|
| Base model | `black-forest-labs/FLUX.1-schnell` |
| Training adapter | `ostris/FLUX.1-schnell-training-adapter` |
| Hardware | A100-80GB (Modal) |
| Network | LoRA, rank 32, alpha 32 |
| Steps | 2000, batch size 2 |
| Optimizer | `adamw8bit`, lr 1e-4, bf16 |
| Scheduler | flowmatch |
| Resolution | 1024, latents cached to disk |
| Caption dropout | 0.05 |

Sample prompts are rendered every 250 steps against a fixed seed, so checkpoint quality is comparable across runs rather than eyeballed. Weights land in a persistent Modal Volume that the inference app mounts read-only, so shipping a new LoRA version is a volume write, not a redeploy.

Training is on schnell (fast, cheap iteration); serving is on dev in pure bf16 (higher fidelity). The adapter transfers.

```bash
modal run train_modal.py
```

---

## Prompt agents

`prompt_from_tweet/` holds a CrewAI crew that converts a tweet into a scene prompt. Four sequential tasks with explicit context chaining:

| Task | Agent | Output |
|---|---|---|
| Analyze tweet | Tweet Analyst | subject, mood, visual elements |
| Describe character | Visual Prompt Writer | canonical character description |
| Logo decision | Tweet Analyst | yes / no, conditioned on the analysis |
| Compose prompt | Visual Prompt Writer | final scene prompt |

Splitting the logo decision into its own task instead of folding it into the writer's instructions is deliberate: a binary decision made by a dedicated task is auditable and does not get lost inside a long generation prompt.

---

## API

```bash
curl -X POST "$MODAL_URL/generate" \
  -H "X-API-Key: $API_KEY" \
  -H "Content-Type: application/json" \
  -d '{"prompt": "comic illustration style, standing in London next to a red phone booth",
       "lora_scale": 0.8, "width": 1024, "height": 1024}'
# -> {"job_id": "...", "status": "pending"}

curl "$MODAL_URL/status/$JOB_ID"
curl "$MODAL_URL/image/$JOB_ID" --output out.jpg
```

| Endpoint | Method | Auth | Purpose |
|---|---|---|---|
| `/generate` | POST | `X-API-Key` | Queue a generation, returns `job_id` |
| `/status/{job_id}` | GET | none | Poll job state |
| `/image/{job_id}` | GET | none | Fetch bytes, evicts the job |
| `/stats` | GET | none | Spend, daily volume, remaining budget |

---

## Running it

**Requirements:** Python 3.10+, Node 20+, a Modal account, an OpenAI key for the agents.

```bash
# Inference API
pip install -r requirements.txt
modal setup
modal secret create hf-secret HF_TOKEN=...
modal secret create api-tokens VALID_TOKENS='["your-token"]'
modal deploy generate_api_modal.py

# Frontend
cd frontend && npm install && npm run dev
```

Local generation without Modal, using SDXL on a consumer GPU:

```bash
python generate_lora.py "comic illustration style, full body, astronaut suit"
```

---

## Repository layout

```
generate_api_modal.py   Modal inference app: GPU worker + API server
train_modal.py          LoRA training job on A100-80GB
generate_lora.py        Local SDXL + LoRA generation (consumer GPU path)
comic_builder.py        PIL compositor for comic-style dialogue bubbles
prompt_from_tweet/      CrewAI crew: tweet -> scene prompt
src/                    Gemini wrappers and system prompts
frontend/               React 19 + TypeScript + Vite, deployed on Vercel
training/               Dataset prep, captioning, training notebooks
```

---

## Known limitations

Stated plainly, because they are the next commits rather than hidden defects.

- **No automated tests and no CI.** The next priority is contract tests on the four endpoints plus a smoke test that asserts adapter load on container start.
- **Job state lives in `modal.Dict`.** Fine at current volume, wrong shape past it. Image bytes belong in object storage with a signed URL, not in a key-value Dict.
- **CORS is fully open** on the inference API and should be pinned to the deployed frontend origin.
- **API key comparison is a substring check**, not an equality check against a parsed token list. This is a real auth weakness and is the first fix queued.
- **Two generation backends coexist** (Modal FLUX and a Gemini path). The Gemini path predates the LoRA work and is scheduled for removal.
