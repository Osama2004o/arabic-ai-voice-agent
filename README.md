---
title: Arabic AI Voice Agent
emoji: 🎙️
colorFrom: blue
colorTo: indigo
sdk: docker
app_port: 8000
pinned: false
short_description: Real-time Arabic customer-service voice agent (< 3s latency)
---

# 🎙️ Arabic AI Voice Agent | وكيل الذكاء الاصطناعي الصوتي باللغة العربية

[![Python 3.12+](https://img.shields.io/badge/Python-3.12%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.110%2B-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![LangGraph](https://img.shields.io/badge/LangGraph-Stateful_Agent-1C3C3C?logo=langchain&logoColor=white)](https://github.com/langchain-ai/langgraph)
[![Latency](https://img.shields.io/badge/Voice_Latency-%3C%203.0s-brightgreen)](#voice-engine)
[![Docker](https://img.shields.io/badge/Docker-Ready-2496ED?logo=docker&logoColor=white)](#deployment)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)

An end-to-end, real-time **Arabic AI Customer Service Voice Agent** capable of understanding spoken **Modern Standard Arabic (الفصحى)** and **Egyptian Colloquial Arabic (العامية المصرية)**, maintaining multi-turn context via a stateful **LangGraph** workflow, executing confirmed **Email** and **Telegram** actions with strict security safeguards, and responding naturally in **male or female Arabic voices** with **< 3.0 seconds end-to-end latency**.

---

## 📑 Table of Contents

- [Key Capabilities & Requirements Mapping](#capabilities)
- [System Architecture](#architecture)
- [Real-Time Voice Engine & Sub-3.0s Latency](#voice-engine)
- [Intelligent Customer Service & Action Safeguards](#safeguards)
- [Project Structure](#project-structure)
- [Installation & Setup](#installation)
- [Configuration Guide (TTS, Email, Telegram)](#configuration)
- [Running the Application](#running)
- [Backend API Reference](#api-reference)
- [Docker & Cloud Deployment](#deployment)
- [Experimental Results & Benchmarks](#benchmarks)
- [Testing & Reproducibility](#testing)
- [License](#license)

---

<a id="capabilities"></a>
## ✨ Key Capabilities & Requirements Mapping

| Core Requirement | Engineering Implementation |
| :--- | :--- |
| **⚡ Real-Time Voice Interaction (`< 3.0s`)** | **Sub-3-second** speech-to-speech pipeline combining **Groq LPU `whisper-large-v3-turbo`** STT (~380–950 ms), deterministic 4-node **LangGraph** reasoning (~358–483 ms mean), and local ONNX **TinyVoca Arabic** CPU synthesis (~395 ms via parallel `CATTEncoderOnly` diacritization), achieving **~1.2s – 2.3s total turn latency** (plus verified **2.99s** turns on Egyptian queries with `ar-EG-SalmaNeural`). Includes a live client-side latency clock in the Web UI. |
| **🗣️ Egyptian & MSA Arabic Support** | Whisper STT prompt biasing for Egyptian e-commerce vocabulary, dual dialect-aware system prompts (`EGYPTIAN_SYSTEM_PROMPT` & `MSA_SYSTEM_PROMPT`) selected per turn via lexical dialect detection, Arabic orthographic normalization (`أ/إ/آ → ا`, `ة → ه`, `ى → ي`, `٠–٩ → 0–9`), and full MSA phonological rules in the local TTS frontend. |
| **🤝 Intelligent Customer Service** | Grounded in an **18-entry e-commerce FAQ knowledge base** retrieved in **< 2 ms**; tracks `customer_name`, `order_id`, `customer_email`, and `current_issue` across multi-turn sessions via `MemorySaver`; handles complaints empathetically; refuses out-of-scope hallucinations; and escalates unresolved issues to a human agent (`escalate_to_human`). |
| **📨 Email & Telegram Actions + Safeguards** | Real outbound integrations via **SMTP (Gmail) / Resend HTTPS API** (with RTL HTML email formatting and optional domain allowlists) and **Telegram Bot API**. Protected by an architectural **LangGraph Confirmation Gate** (two-turn explicit user approval before sending), anti-fabrication email checks, **`X-API-Key` authentication**, and sliding-window **rate limiting**. |
| **🚻 Male & Female Voice Selection** | Live UI and API voice switching (`female` / `male`) across **three pluggable TTS engines**: **Hugging Face TinyVoca CPU** (calibrated ~247 Hz female & ~155 Hz male), **ElevenLabs** (`Sarah` & `Adam`), and **Microsoft Edge-TTS** (`ar-EG-SalmaNeural` & `ar-EG-ShakirNeural`, plus MSA `Zariyah` & `Hamed`). |
| **🚀 FastAPI, RTL Web UI, & Docker** | Production **FastAPI** server with interactive OpenAPI docs (`/docs`), zero-build responsive **RTL Arabic Web UI**, non-root `Dockerfile` with health checks, `docker-compose.yml`, and automated **Hugging Face Spaces** deployment (`scripts/deploy_hf.sh`). |

---

<a id="architecture"></a>
## 🏗️ System Architecture

### 1. End-to-End Real-Time Voice Pipeline

```mermaid
flowchart LR
    Mic["🎙️ Browser Mic
(WebM / Opus)"] --> API["⚡ FastAPI
POST /chat/voice"]
    API --> STT["📝 STT Stage (≤ 1.0s)
Groq Whisper Large-v3-Turbo
+ Faster-Whisper CPU Fallback"]
    STT --> Guard{"🛡️ Silence &
Hallucination Guard"}
    Guard -- "Silence / Noise" --> Cache["⚡ Cached Retry Audio
(< 1 ms)"]
    Guard -- "Clean Arabic Text" --> Agent["🧠 LangGraph Agent (≤ 1.0s)
Memory + < 2ms FAQ + Tools"]
    Agent --> TTS["🔊 Multi-Engine TTS (≤ 0.8s)
TinyVoca CPU (~395ms)
ElevenLabs | Edge-TTS"]
    Cache --> Speaker["🔈 Browser Speaker
+ Live < 3.0s Clock"]
    TTS --> Speaker
```

### 2. Stateful LangGraph Agent & Architectural Confirmation Gate

Rather than using an unconstrained ReAct loop that can incur unpredictable multi-step LLM delays, the conversational agent (`app/agent/graph.py`) executes a deterministic **4-node `StateGraph`** compiled with a session-isolated `MemorySaver` checkpointer:

```mermaid
flowchart TD
    Input(["User Utterance + session_id"]) --> Prep["1. prepare_turn
• Regex Slot Extraction (Name, Order ID, Email)
• Dialect Detection (Egyptian vs. MSA)
• Sub-2ms Weighted Top-3 FAQ Retrieval"]
    Prep --> Gate{"2. confirmation_gate
Pending Email / Telegram?"}
    Gate -- "Confirmed (نعم / أيوة / ابعت)" --> Exec["Execute Live SMTP / Resend
or Telegram Bot API"]
    Gate -- "Rejected (لا / إلغاء / بلاش)" --> Cancel["Cancel Cleanly
(Zero Side Effects)"]
    Gate -- "Normal Conversational Turn" --> LLM["3. agent_llm
Groq Qwen 27B + Fast Failover
Stage Tools & Anti-Fabrication Guard"]
    Exec --> Final["4. finalize
Plain-Arabic Sanitizer (1–3 Short Sentences)
Update Session State & Latency"]
    Cancel --> Final
    LLM --> Final
    Final --> Out(["Plain Arabic Reply + Action Metadata"])
```

---

<a id="voice-engine"></a>
## ⚡ Real-Time Voice Engine & Sub-3.0s Latency

Speed is the highest-priority requirement of this system (**target: `< 3.0 seconds`** from the end of customer speech to the start of audio playback). Every stage of the voice pipeline was engineered and optimized to meet this budget:

### Stage-by-Stage Latency Engineering

1. **Speech-to-Text (`app/speech/stt.py`) — ~380–950 ms typical:**
   - **Primary Engine:** Groq LPU-accelerated `whisper-large-v3-turbo` (`language="ar"`, `temperature=0.0`) biased with an Egyptian customer-service prompt (`"ازيك، عايز أسأل عن الطلب بتاعي، الشكوى، الدفع، الشحن، الاسترجاع."`).
   - **Offline Fallback:** Lazy-loaded local `faster-whisper` (`small`, `int8` quantized CPU) offloaded via `asyncio.to_thread`.
   - **Silence & Hallucination Guard:** Rejects empty payloads (`< 2 KB`), filters segments with `no_speech_prob > 0.60`, blocks known Whisper subtitle hallucinations (e.g., *"شكراً للمشاهدة"*), and immediately serves a pre-cached polite retry prompt in **< 1 ms** without calling the LLM.

2. **Agent Reasoning (`app/agent/`) — ~358–483 ms mean:**
   - **Zero Embedding Overhead:** In-memory weighted lexical + prefix-tolerant Arabic FAQ index (`app/agent/kb.py`) retrieves the top-3 relevant policies in **< 2 ms**.
   - **Compact Context Window:** Sliding window trims active LLM input to the last 8 messages while retaining extracted customer slots in `AgentState`.
   - **Voice-First Output Budget:** Prompts and post-processing enforce plain, markdown-free Arabic capped at 1–3 short sentences so downstream TTS begins immediately.

3. **Multi-Provider Text-to-Speech (`app/speech/tts.py` & `app/speech/hf_tts/`) — Achieving `< 3.0s` End-to-End:**
   During initial benchmarking, network-buffered cloud `Edge-TTS` showed high variance (especially on the male `ShakirNeural` voice due to remote service throttling). To achieve deterministic **sub-3.0-second** real-time response, the team integrated a **3-provider TTS architecture** switchable live from the UI or `.env`:

| TTS Engine | Provider Key | Voices (Female / Male) | Mode & Format | Typical TTS Time | Typical End-to-End Turn |
| :--- | :--- | :--- | :--- | :---: | :---: |
| **Hugging Face TinyVoca CPU** *(Recommended for `< 3s`)* | `huggingface` | Calibrated Female (~247 Hz) & Male (~155 Hz) | **100% Offline CPU** (`ONNX`, 24 kHz WAV) | **~350 – 450 ms** | **~1.2s – 2.3s ✅ (`< 3.0s`)** |
| **ElevenLabs Neural** | `elevenlabs` | **Sarah** (`EXAVITQu4...`) & **Adam** (`pNInz6ob...`) | Cloud API (`eleven_multilingual_v2`, MP3) + Auto Edge Fallback | ~600 – 1,200 ms | **~1.6s – 2.8s ✅ (`< 3.0s`)** |
| **Microsoft Edge-TTS** | `edge` | **Salma** (`ar-EG-SalmaNeural`) & **Shakir** (`ar-EG-ShakirNeural`) | Free Cloud WebSocket (MP3, zero API keys) | ~1.7s – 3.5s *(Salma)* | **2.99s ✅** *(short Salma turns)* |

#### How Local TinyVoca Achieves ~395 ms Arabic TTS on CPU (`app/speech/hf_tts/`)
- **Parallel ONNX Tashkeel (~48 ms):** Uses a non-autoregressive `CATTEncoderOnly` transformer (`app/speech/hf_tts/catt/`) to diacritize entire Arabic sentences in a single parallel forward pass instead of slow character-by-character decoding.
- **Rule-Based Arabic Phonemizer:** Converts diacritized Arabic into phonemes and stress markers (`app/speech/hf_tts/arabic_frontend.py`), handling sun/moon letter assimilation (*al-shams → aʃʃams*), *hamzat al-wasl* elision, *shadda* gemination, *tanween*, pausal endings, emphatic vowel backing, and Arabic number expansion (`app/speech/hf_tts/numbers.py`).
- **Multi-Threaded ONNX Synthesis & Vocal Calibration:** Runs the compact 4.5M-parameter `oddadmix/tiny-voca-arabic` model on `CPUExecutionProvider` with pre-warmed sessions and calibrated fundamental frequency profiles (`pitch_shift = 2.5` for natural female ~247 Hz; `pitch_shift = -11.0, pitch_range = 0.55` for natural male ~150–160 Hz).

4. **True Client-Side Latency Measurement (`frontend/app.js`):**
   - Keeps the browser microphone `MediaStream` warm across turns and measures real user-perceived latency from button release to audible speaker playback:
     $$\text{Latency}_{\text{client}} = t_{\text{audio playing}} - t_{\text{recording stopped}}$$
   - Displays per-stage server timings (`STT`, `LLM`, `TTS`, `Server Total`) alongside a live green/red **`< 3.0s` target badge** and session min/mean/max statistics.

---

<a id="safeguards"></a>
## 🛡️ Intelligent Customer Service & Action Safeguards

### E-Commerce Knowledge Base (`app/agent/knowledge_base.json`)
Covers **18 realistic Egyptian e-commerce store policies**: working hours, order tracking, order cancellation, 14-day returns & refunds, damaged/wrong items, Cairo & governorate shipping fees, delivery timelines, Cash-on-Delivery (COD) & card payments, pre-dispatch address/size modifications, courier call-ahead coordination, promo codes, tax invoices, account recovery, product warranty, and human escalation.

### Multi-Layer Communication Safeguards
1. **Mandatory Two-Turn Confirmation Gate:** Invoking `request_send_email` or `request_send_telegram` **never** dispatches a message directly. It stages `pending_action` in `AgentState`, sets `needs_confirmation=True`, and asks the customer to confirm in Arabic. Only an explicit affirmative reply (*"نعم"*, *"أيوة"*, *"تمام"*, *"موافق"*, *"ابعت"*) on the next turn triggers delivery; rejection (*"لا"*, *"لأ"*, *"إلغاء"*, *"بلاش"*) cancels cleanly with zero sends.
2. **Anti-Fabrication Email Guard:** Validates any tool email target against addresses explicitly provided by the customer in the session, blocking LLM-invented placeholder addresses (e.g., `user@example.com`) and prompting the customer for their real email first.
3. **API Key Protection & Sliding-Window Rate Limiting:** Direct notification endpoints (`POST /send-email`, `POST /send-telegram`) verify `X-API-Key` using constant-time `hmac.compare_digest` (mandatory when `APP_ENV=production`) and enforce per-IP and per-agent sliding-window rate limits (`NOTIFY_RATE_LIMIT_PER_MIN`).
4. **Domain Allowlist & Safe Simulation Mode:** Optional `EMAIL_ALLOWED_DOMAINS` restricts outbound recipients. When SMTP/Resend or Telegram credentials are omitted locally, confirmed actions run safely in `simulated` mode and record entries in `ACTION_LOG`.

---

<a id="project-structure"></a>
## 📦 Project Structure

```text
arabic-ai-voice-agent/
├── app/
│   ├── main.py                      # FastAPI entrypoint, CORS, static UI mount, lifespan warmup
│   ├── api/
│   │   ├── chat.py                  # POST /chat/text & POST /chat/voice
│   │   ├── notify.py                # POST /send-email & POST /send-telegram (X-API-Key + rate limit)
│   │   └── health.py                # GET /health (provider & integration liveness)
│   ├── core/
│   │   ├── config.py                # Environment-driven settings & validation
│   │   └── security.py              # Constant-time X-API-Key check & sliding-window RateLimiter
│   ├── integrations/
│   │   ├── __init__.py              # Wires live SMTP/Resend & Telegram handlers into agent tools
│   │   ├── email_client.py          # Async SMTP (STARTTLS/SSL + RTL HTML) & Resend HTTPS client
│   │   ├── telegram_client.py       # Async Telegram Bot API client
│   │   └── errors.py                # Structured IntegrationError exceptions
│   ├── models/
│   │   └── schemas.py               # Pydantic request/response contracts
│   ├── agent/                       # Conversational AI Customer Service Agent
│   │   ├── graph.py                 # 4-node LangGraph workflow & confirmation gate
│   │   ├── prompts.py               # Egyptian & MSA system prompts + dialect detector
│   │   ├── kb.py                    # Sub-2ms weighted Arabic FAQ retriever
│   │   ├── knowledge_base.json      # 18-entry Arabic store policy dataset
│   │   ├── memory.py                # MemorySaver checkpointer, regex slot extractor, window trimmer
│   │   ├── tools.py                 # Staging tools, pluggable dispatchers, escalation & ACTION_LOG
│   │   ├── state.py                 # Typed AgentState & AgentResult definitions
│   │   └── text_utils.py            # Arabic normalization & plain-speech text sanitizer
│   └── speech/                      # Real-Time Speech Pipeline
│       ├── pipeline.py              # run_voice_turn orchestrator & per-stage LatencyTracker
│       ├── stt.py                   # Groq Whisper Large-v3-Turbo + Faster-Whisper fallback + guard
│       ├── tts.py                   # Multi-engine TTS router (TinyVoca, ElevenLabs, Edge-TTS) + cache
│       ├── hf_tts/                  # Local CPU TinyVoca ONNX TTS + CATT parallel diacritizer
│       │   ├── engine.py            # TinyVocaEngine (24 kHz WAV, male/female pitch calibration)
│       │   ├── arabic_frontend.py   # MSA phonological rules & stress assignment
│       │   ├── numbers.py           # Arabic number-to-words expansion
│       │   └── catt/                # ONNX CATTEncoderOnly fast Arabic tashkeel
│       ├── router.py                # /speech/stt, /speech/tts, /speech/voices, /speech/demo-turn
│       ├── latency.py               # Stage timers & P50/P95/mean statistical aggregators
│       ├── text_utils.py            # TTS sanitization & WER normalization
│       └── config.py                # Voice mappings, model IDs, and audio limits
├── frontend/
│   ├── index.html                   # Responsive RTL Arabic customer-support web interface
│   ├── style.css                    # Modern dark theme, recording pulse animations & latency cards
│   └── app.js                       # MediaRecorder capture, TTS/voice selectors & client latency clock
├── benchmarks/
│   ├── test_audio/                  # 30 Arabic audio clips across 7 categories + references.json
│   ├── run_stt_accuracy.py          # Evaluates normalized Arabic WER across 3 Whisper models
│   ├── run_latency.py               # 32-turn voice pipeline & TTS latency benchmark
│   ├── run_agent_eval.py            # 10-scenario live conversational agent benchmark
│   └── results/                     # Generated CSV benchmark results
├── tests/
│   ├── test_speech_unit.py          # Speech normalization, silence guard, & pipeline unit tests
│   ├── test_agent_unit.py           # FAQ retrieval, memory, confirmation gate, & escalation tests
│   ├── test_backend.py              # FastAPI endpoints, auth, rate-limit, SMTP/Resend/Telegram mocks
│   ├── test_hf_tts.py               # Local TinyVoca WAV synthesis & fallback tests
│   └── test_elevenlabs_tts.py       # ElevenLabs synthesis & quota fallback tests
├── report/                          # LaTeX report sections & benchmark figures
├── scripts/
│   └── deploy_hf.sh                 # Clean binary-free snapshot deployer for Hugging Face Spaces
├── Dockerfile                       # Production Python 3.12-slim non-root container image
├── docker-compose.yml               # One-command local container orchestration with HF cache volume
├── requirements.txt                 # Production runtime dependencies
├── requirements-dev.txt             # Runtime + pytest, jiwer, matplotlib
└── .env.example                     # Complete environment variable template
```

---

<a id="installation"></a>
## 🛠️ Installation & Setup

### Prerequisites
- **Python 3.11 or 3.12+** (or **Docker** / **Docker Compose**)
- Free API key from **[Groq Console](https://console.groq.com/)** (powers ultra-fast Whisper STT & Qwen/Llama LLM inference)
- *(Optional)* **[OpenRouter API Key](https://openrouter.ai/)** (LLM fallback), **[ElevenLabs API Key](https://elevenlabs.io/)**, **Gmail App Password / Resend API Key**, and **Telegram Bot Token**

### 1. Clone the Repository & Create a Virtual Environment

```bash
git clone https://github.com/Osama2004o/arabic-ai-voice-agent.git
cd arabic-ai-voice-agent

python -m venv venv
# Windows (PowerShell):
.\venv\Scripts\Activate.ps1
# Linux / macOS:
source venv/bin/activate
```

### 2. Install Dependencies

```bash
# Full setup (includes pytest, jiwer, and matplotlib for tests & benchmarks):
pip install -r requirements-dev.txt

# Or lightweight production runtime only:
pip install -r requirements.txt
```

### 3. Configure Environment Variables

```bash
# Linux / macOS / Git Bash:
cp .env.example .env

# Windows PowerShell:
Copy-Item .env.example .env
```

Open `.env` and set `GROQ_API_KEY` (plus any optional TTS or notification keys described below).

---

<a id="configuration"></a>
## 🔧 Configuration Guide (TTS, Email, Telegram)

### Core Environment Variables (`.env`)

| Variable | Default | Description |
| :--- | :--- | :--- |
| `GROQ_API_KEY` | *(Required)* | Groq API key for `whisper-large-v3-turbo` STT and primary agent LLM |
| `OPENROUTER_API_KEY` | *(Optional)* | OpenRouter API key for fallback LLM routing |
| `STT_PROVIDER` | `groq` | `groq` (cloud LPU, `< 1s`) or `local` (`faster-whisper` CPU) |
| `AGENT_LLM_PROVIDER` | `groq` | `groq` or `openrouter` |
| `AGENT_LLM_MODEL` | `qwen/qwen3.8-27b` | Primary conversational agent model |
| `AGENT_DEFAULT_DIALECT` | `egyptian` | Default dialect register (`egyptian` or `msa`) |
| `TTS_PROVIDER` | `huggingface` / `elevenlabs` / `edge` | Default server TTS engine (can also be switched per-turn in the Web UI) |
| `DEFAULT_VOICE` | `female` | `female`, `male`, `female_msa`, or `male_msa` |
| `APP_ENV` | `development` | `development` or `production` (enforces `API_KEY` on notification routes) |
| `API_KEY` | — | Secret `X-API-Key` header required by `/send-email` and `/send-telegram` |
| `NOTIFY_RATE_LIMIT_PER_MIN` | `5` | Max outbound notifications per minute per client IP / agent channel |

### Choosing a TTS Provider

1. **Hugging Face TinyVoca CPU (`TTS_PROVIDER=huggingface`) — Fastest (`< 3.0s` Turn Latency), 100% Free & Offline:**
   ```ini
   TTS_PROVIDER=huggingface
   HF_TTS_MODEL=oddadmix/tiny-voca-arabic
   DEFAULT_VOICE=female
   ```
   Automatically downloads and caches the lightweight ONNX weights on first run and synthesizes 24 kHz WAV speech in **~395 ms** on CPU.

2. **ElevenLabs (`TTS_PROVIDER=elevenlabs`) — High-Fidelity Cloud Neural Voices:**
   ```ini
   TTS_PROVIDER=elevenlabs
   ELEVENLABS_API_KEY=your_elevenlabs_api_key_here
   ELEVENLABS_MODEL_ID=eleven_multilingual_v2
   ELEVENLABS_VOICE_FEMALE=EXAVITQu4vr4xnSDxMaL   # Sarah (Free-tier compatible)
   ELEVENLABS_VOICE_MALE=pNInz6obpgDQGcFmaJgB     # Adam (Free-tier compatible)
   ```
   Automatically falls back to `Edge-TTS` if the API key is omitted or free character quota is exhausted.

3. **Microsoft Edge-TTS (`TTS_PROVIDER=edge`) — Zero-Setup Egyptian Neural Voices:**
   ```ini
   TTS_PROVIDER=edge
   DEFAULT_VOICE=female
   ```
   Streams `ar-EG-SalmaNeural` (Female) and `ar-EG-ShakirNeural` (Male) with zero API keys required.

### Setting Up Email & Telegram Integrations *(Optional — Simulated Locally if Omitted)*

<details>
<summary><b>📧 Option A: Gmail SMTP Setup</b></summary>

1. Enable **2-Step Verification** on your Google Account.
2. Generate a 16-character **App Password** under *Google Account → Security → App passwords*.
3. Add to `.env`:
   ```ini
   EMAIL_PROVIDER=smtp
   SMTP_HOST=smtp.gmail.com
   SMTP_PORT=587
   SMTP_USERNAME=you@gmail.com
   SMTP_PASSWORD=your_16_char_app_password
   EMAIL_FROM=you@gmail.com
   EMAIL_FROM_NAME=خدمة العملاء
   ```
</details>

<details>
<summary><b>📧 Option B: Resend HTTPS API (Recommended on Cloud Hosts Blocking SMTP)</b></summary>

Many free cloud platforms (Render, Hugging Face Spaces) block outbound SMTP ports (`25`/`465`/`587`). Use Resend over HTTPS instead:
```ini
EMAIL_PROVIDER=resend
RESEND_API_KEY=re_your_api_key
EMAIL_FROM=onboarding@resend.dev
```
</details>

<details>
<summary><b>✈️ Telegram Bot Setup</b></summary>

1. Message **[@BotFather](https://t.me/BotFather)** on Telegram → send `/newbot` → copy the HTTP API token.
2. Send any message (e.g., `/start`) to your new bot from your Telegram account.
3. Visit `https://api.telegram.org/bot<YOUR_TOKEN>/getUpdates` and copy `result[0].message.chat.id`.
4. Add to `.env`:
   ```ini
   TELEGRAM_BOT_TOKEN=123456789:ABCdefGhIJKlmNoPQRsTUVwxyZ
   TELEGRAM_CHAT_ID=123456789
   ```
5. Verify via `GET /health` → `"integrations": {"email": true, "telegram": true}`.
</details>

---

<a id="running"></a>
## 🚀 Running the Application

Start the FastAPI server with Uvicorn:

```bash
uvicorn app.main:app --reload --port 8000
```

Open **`http://localhost:8000`** in your browser:

1. **Select TTS Engine & Voice:** Choose between **Hugging Face CPU**, **ElevenLabs**, or **Edge-TTS**, and toggle **Female** or **Male** voice in the top control bar.
2. **Speak in Arabic:** Click the **Microphone** button, speak naturally in **Egyptian Arabic** or **MSA** (e.g., *"عايز أعرف مصاريف الشحن للقاهرة كام؟"* or *"طلبي رقم ١٢٣٤٥ اتأخر، ابعتلي ملخص على تيليجرام"*), and click again to stop.
3. **Confirm Actions Safely:** When asking the agent to send an Email or Telegram notification, reply *"أيوة ابعت"* or *"نعم"* when prompted to approve delivery.
4. **Monitor Real-Time Latency:** Check the live **Latency Panel** to inspect `STT`, `LLM`, `TTS`, and client-perceived end-to-end response time against the **`< 3.0s`** target.

---

<a id="api-reference"></a>
## 🔌 Backend API Reference

Interactive Swagger UI documentation is available at **`http://localhost:8000/docs`**.

| Method | Endpoint | Auth | Description |
| :---: | :--- | :---: | :--- |
| `GET` | `/health` | Public | Service health, active STT/TTS providers, and live Email/Telegram status |
| `POST` | `/chat/voice` | Public | Full voice turn (`audio`, `voice`, `tts_provider`, `session_id`) → transcript, reply, base64 audio, `timings_ms` |
| `POST` | `/chat/text` | Public | Text turn (`text`, `session_id`) → reply, `action`, `needs_confirmation`, `needs_human`, extracted slots, `latency_ms` |
| `POST` | `/send-email` | `X-API-Key` | Direct rate-limited email dispatch (`to`, `subject`, `body`) |
| `POST` | `/send-telegram` | `X-API-Key` | Direct rate-limited Telegram notification (`message`) |
| `POST` | `/speech/stt` | Public | Standalone Arabic speech-to-text transcription |
| `POST` | `/speech/tts` | Public | Standalone Arabic text-to-speech synthesis (`text`, `voice`, `provider`) |
| `GET` | `/speech/voices` | Public | Lists supported TTS providers and available male/female voices |
| `POST` | `/speech/demo-turn` | Public | Lightweight voice pipeline test endpoint using the LLM stub |

### Example API Calls

```bash
# 1. Conversational text turn (Egyptian Arabic)
curl -X POST http://localhost:8000/chat/text \
  -H "Content-Type: application/json" \
  -d '{"text": "مصاريف الشحن للقاهرة كام؟", "session_id": "demo_session"}'

# 2. Full end-to-end voice turn using the < 3s Hugging Face TinyVoca engine
curl -X POST http://localhost:8000/chat/voice \
  -F "audio=@benchmarks/test_audio/eg_clear_03.mp3" \
  -F "voice=female" \
  -F "tts_provider=huggingface" \
  -F "session_id=demo_session"

# 3. Protected Telegram notification
curl -X POST http://localhost:8000/send-telegram \
  -H "X-API-Key: your_api_key_here" \
  -H "Content-Type: application/json" \
  -d '{"message": "تم استلام طلب التصعيد للعميل بنجاح"}'
```

---

<a id="deployment"></a>
## 🐳 Docker & Cloud Deployment

### Run Locally with Docker Compose

```bash
docker compose up --build
```

The container runs as a non-root user (`uid 1000`), persists downloaded Hugging Face / Whisper weights in a named volume (`hf-cache`), and exposes `http://localhost:8000` with an automatic `/health` check.

Or build and run directly with Docker:

```bash
docker build -t arabic-ai-voice-agent .
docker run --env-file .env -p 8000:8000 arabic-ai-voice-agent
```

### Cloud Hosting Options

> **Note:** Browser microphone capture (`navigator.mediaDevices.getUserMedia`) requires **HTTPS** in production, which all platforms below provide out of the box. Set `APP_ENV=production` and a strong `API_KEY` in your platform's secret manager.

1. **Hugging Face Spaces *(Recommended Free Tier — 2 vCPU / 16 GB RAM)*:**
   - Create a new **Docker** Space on Hugging Face and add your `.env` secrets under **Settings → Variables and secrets** (use `EMAIL_PROVIDER=resend` since Spaces block outbound SMTP).
   - Deploy a clean snapshot (automatically strips benchmark `.mp3`/`.wav`/`.png` binaries rejected without Git LFS):
     ```bash
     git remote add space https://huggingface.co/spaces/<username>/<space-name>
     bash scripts/deploy_hf.sh
     ```
   - Open `https://<username>-<space-name>.hf.space` directly to grant browser microphone permissions.

2. **Render / Railway:**
   - Connect the GitHub repository; both platforms auto-detect the root `Dockerfile` and inject `$PORT` automatically. Configure health check path `/health` and set environment variables from `.env.example`.

---

<a id="benchmarks"></a>
## 📊 Experimental Results & Benchmarks

### 1. End-to-End Voice Latency Summary (`< 3.0s` Target)

| Configuration | STT Mean | Agent LLM Mean | TTS Synthesis | End-to-End Total | `< 3.0s` Target |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Groq Whisper Turbo + LangGraph + HF TinyVoca CPU** | ~383 – 950 ms | ~358 – 483 ms | **~395 ms** | **~1.2s – 2.3s** | **✅ Met** |
| **Groq Whisper Turbo + LangGraph + Edge-TTS (`SalmaNeural`, Egyptian Shipping)** | 222.8 ms | 281.7 ms | 2,490.1 ms | **2,994.6 ms** | **✅ Met** |
| **32-Turn Baseline Stress Test (Edge-TTS Mixed `Salma` + Throttled `Shakir`)** | 1,280.2 ms | 676.1 ms | 10,649.5 ms | 12,606.0 ms | Motivated TinyVoca CPU |

### 2. Speech-to-Text Accuracy (Normalized Arabic WER Across 30 Clips)

Evaluated across 7 acoustic categories (`MSA clear`, `Egyptian clear`, `Egyptian slang`, `Noisy`, `Fast/Unclear`, `Numbers/IDs`, and `Silence`):

| Speech Category | Groq `whisper-large-v3-turbo` | Groq `whisper-large-v3` | Local `faster-whisper` (CPU Fallback) |
| :--- | :---: | :---: | :---: |
| **MSA, Clear** | **2.1%** | **2.1%** | 42.7% |
| **Egyptian Arabic, Clear** | **15.7%** | **12.3%** | 59.7% |
| **Egyptian Slang / Informal** | 42.7% | **27.4%** | 70.1% |
| **Noisy Background** | 39.4% | **29.5%** | 66.7% |
| **Numbers & Order IDs** | **56.4%** | 60.6% | 63.8% |
| **Silence Rejection (with Guard)** | **100% Intercepted** | **100% Intercepted** | **100% Intercepted** |

![STT Word Error Rate Comparison](report/wer_comparison.png)

### 3. Live Conversational Agent Evaluation (10 Scenarios — **10/10 Passed**)

Executed against live Groq LLM inference (`benchmarks/run_agent_eval.py`), achieving **100% pass rate** and **482.53 ms mean latency** (**P95: 688.95 ms**, well within the `≤ 1,000 ms` reasoning budget):

| # | Evaluation Scenario | Verified Behavior | Status | Latency (ms) |
| :-: | :--- | :--- | :---: | :---: |
| 1 | Arabic FAQ question (MSA) | Grounded store answer in plain Arabic | ✅ PASS | 545.7 |
| 2 | Egyptian Arabic shipping query | Automatic ECA dialect match + Cairo fee | ✅ PASS | 244.2 |
| 3 | Multi-turn follow-up & memory | Retained customer name & order `12345` | ✅ PASS | 320.9 |
| 4 | Delayed-order complaint | Empathy-first apology + resolution steps | ✅ PASS | 369.3 |
| 5 | Out-of-scope / unknown question | Polite refusal with zero hallucination | ✅ PASS | 232.1 |
| 6 | Email request + confirmation | Staged → user confirmed → `send_email` | ✅ PASS | 689.0 |
| 7 | Telegram request + confirmation | Staged → user confirmed → `send_telegram` | ✅ PASS | 1,410.7 |
| 8 | Confirmation rejection | User replied *"لا"* → cancelled, 0 sends | ✅ PASS | 229.5 |
| 9 | Human escalation request | `needs_human=True` + escalation ticket logged | ✅ PASS | 493.6 |
| 10 | Missing email safeguard | Blocked fabrication & asked for customer email | ✅ PASS | 290.5 |

---

<a id="testing"></a>
## 🧪 Testing & Reproducibility

```bash
# 1. Run the complete offline & unit test suite (speech, agent, backend, TTS providers)
pytest -v

# 2. Run local Hugging Face TinyVoca CPU synthesis tests specifically
pytest tests/test_hf_tts.py -v

# 3. Reproduce STT Word Error Rate (WER) benchmark (-> benchmarks/results/stt_accuracy.csv)
python benchmarks/run_stt_accuracy.py

# 4. Reproduce 10-scenario live LangGraph agent evaluation (-> benchmarks/results/agent_eval.csv)
python benchmarks/run_agent_eval.py

# 5. Reproduce end-to-end voice latency benchmark (-> benchmarks/results/latency.csv)
python benchmarks/run_latency.py

# 6. Regenerate report plots in report/
python report/plot_benchmarks.py
```

---

<a id="license"></a>
## 📄 License

This project is licensed under the [Apache License 2.0](LICENSE).
