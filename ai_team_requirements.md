# ViewTec ⇄ AI Team — Speech-to-Text Integration Requirements

**Purpose:** remove every ambiguity between the Laravel API (`api.viewtec.com`) and the AI service so both sides build to the *same* contract. Everything marked **FIXED** is already implemented and tested on our side. Everything marked **PROPOSED** is our best guess and needs the AI team's confirmation (Section 9).

---

## 1. Flow overview

```mermaid
sequenceDiagram
    participant FE as Frontend (mic button)
    participant API as Laravel API
    participant Q as Queue (ai)
    participant AI as AI service
    FE->>API: POST /api/v1/voice/transcriptions (audio)
    API-->>FE: 202 {id: ULID, status: queued}
    API->>Q: ForwardAudioToAi
    Q->>AI: POST {AI_BASE_URL}/v1/transcriptions (multipart + HMAC headers)
    alt Synchronous
        AI-->>Q: 200 {request_id, transcript}
        Q->>API: status = completed
    else Asynchronous
        AI-->>Q: 202 {request_id}
        AI->>API: POST /api/v1/webhooks/ai/transcriptions (JSON + HMAC)
        API-->>AI: 200
    end
    FE->>API: GET /api/v1/voice/transcriptions/{ULID} (poll)
```

The AI service may answer **synchronously** (transcript in the response) or **asynchronously** (callback). Pick one per deployment and tell us (Section 9, Q1).

---

## 2. Shared secret & environments (FIXED)

| Item | Value |
|---|---|
| Shared secret | One string, `AI_HMAC_SECRET`, exchanged out-of-band (never in chat/email/git). Min 32 random bytes recommended. |
| Algorithm | **HMAC-SHA256**, output as **lowercase hex** (64 chars). |
| Timestamp | **Unix seconds** as a decimal string (e.g. `1795000000`). |
| Clock tolerance | **±300 seconds** between sender and receiver. Both sides must run NTP. |
| Transport | HTTPS only. |
| Environments | `staging` and `production` use **different** secrets and URLs. |

---

## 3. Request 1 — Laravel → AI (FIXED, path/fields PROPOSED)

`POST {AI_BASE_URL}/v1/transcriptions`
`Content-Type: multipart/form-data`

**Headers**

| Header | Value |
|---|---|
| `X-ViewTec-Timestamp` | Unix seconds when we sent the request |
| `X-ViewTec-Signature` | `hex(HMAC_SHA256(secret, "{timestamp}.{ulid}.{callback_url}"))` |
| `Accept` | `application/json` |

**Multipart parts**

| Part | Type | Notes |
|---|---|---|
| `audio` | file | Original bytes, filename `<ulid>.<ext>`, part `Content-Type` = stored mime |
| `ulid` | text | 26-char ULID. **Our primary key for this job — echo it back verbatim.** |
| `language` | text | `ar` or `en` |
| `context` | text | e.g. `visits.notes`, `opportunities.notes` (may be empty) |
| `callback_url` | text | Absolute HTTPS URL of our webhook (Section 4) |

> The signature covers **timestamp + ulid + callback_url** only (not the audio bytes). The AI service **must verify the signature before fetching/processing anything**.

**Audio constraints (FIXED)**

| Constraint | Value |
|---|---|
| Accepted mimes | `audio/webm`, `video/webm`, `audio/mp4`, `video/mp4`, `application/mp4`, `audio/m4a`, `audio/x-m4a`, `audio/aac`, `audio/x-aac`, `audio/x-hx-aac-adts`, `audio/wav`, `audio/x-wav`, `audio/wave`, `audio/vnd.wave`, `audio/mpeg`, `audio/mp3`, `audio/x-mp3`, `audio/ogg`, `application/ogg` |
| Max size | 25 MB |
| Max duration | 120 seconds |
| Languages | `ar`, `en` (default `ar`) |

Browser recordings are typically `audio/webm;codecs=opus` or `audio/mp4` (Safari). The AI service **must decode all listed mimes**.

### Required response (PROPOSED)

| Case | Status | Body |
|---|---|---|
| Accepted, result later | `202` | `{"request_id": "<your-job-id>"}` |
| Accepted, result immediately | `200` | `{"request_id": "<id>", "transcript": "<text>"}` |
| Bad signature / expired timestamp | `401` | `{"message": "..."}` |
| Unsupported audio / too long | `422` | `{"message": "..."}` |

Rules we implement:
- A non-empty string `transcript` in the response ⇒ we mark the job **completed** immediately.
- No `transcript` ⇒ we mark it **processing** and wait for the webhook.
- Any non-2xx or timeout (**30 s HTTP timeout**) ⇒ failure. We **retry up to 3 times** with backoff **5 s → 15 s → 45 s**, then mark the job **failed**.
- Therefore the AI endpoint must be **idempotent on `ulid`**: a retry with the same `ulid` must not create duplicate work or duplicate callbacks.
- `request_id` is stored for support/debugging (max 120 chars).

---

## 4. Request 2 — AI → Laravel webhook (FIXED)

`POST {APP_URL}/api/v1/webhooks/ai/transcriptions`
`Content-Type: application/json`

**Headers**

| Header | Value |
|---|---|
| `X-ViewTec-Timestamp` | Unix seconds when **you** send (fresh on every attempt) |
| `X-ViewTec-Signature` | `hex(HMAC_SHA256(secret, "{timestamp}.{raw_request_body}"))` |

(`X-Timestamp` / `X-Signature` are accepted as aliases.)

**Body**

```json
{
  "ulid": "01JTESTULID0000000000000AB",
  "status": "completed",
  "transcript": "نص التفريغ هنا",
  "request_id": "r1"
}
```

Failure form:

```json
{ "ulid": "01JTESTULID0000000000000AB", "status": "failed", "error": "Audio unintelligible", "request_id": "r1" }
```

| Field | Rule |
|---|---|
| `ulid` | Required, exactly 26 chars, must be the ULID we sent |
| `status` | Required: `completed` or `failed` only |
| `transcript` | **Required when `completed`**; plain UTF-8 text |
| `error` | Optional, max 2000 chars (use with `failed`) |
| `request_id` | Optional, max 120 chars |

> **Critical:** sign the **exact raw bytes** you send. Re-serialising JSON (spacing, key order, Unicode escaping) after signing breaks the signature. Arabic text must be signed in the same encoding (UTF-8) it is sent in.

**Our responses**

| Status | Meaning | What the AI team should do |
|---|---|---|
| `200` | Accepted. `"idempotent": true` means we already had a completed result | Stop retrying |
| `401` | Missing/invalid signature, or timestamp outside ±300 s | Fix signing/clock; do not blindly retry |
| `403` | Source IP not in our allow-list | Give us your egress IPs (Section 9, Q4) |
| `404` | Unknown `ulid` | Do not retry |
| `409` | **Replay:** exact same (timestamp, signature) already seen | Treat as success if you already got `200` before; otherwise resend with a **new timestamp** |
| `422` | Body validation failed (see error list) | Fix payload |
| `5xx` / timeout | Our problem | Retry with exponential backoff, **new timestamp each attempt** |

Delivery expectations on the AI side: at-least-once delivery, retry on `5xx`/timeout (suggest 5 attempts over ~10 min), stop on `200`/`404`/`409`.

---

## 5. Test vectors (verify your signing before integration)

Secret: `test-secret` · Timestamp: `1795000000` · ULID: `01JTESTULID0000000000000AB`

**A. Outbound signature** (string signed: `1795000000.01JTESTULID0000000000000AB.https://api.example.com/api/v1/webhooks/ai/transcriptions`)

```
434dcfbc22ef37ba24856f6bcdc8c8b5e27481887743d53dbf1638e7e8383870
```

**B. Webhook signature** (body exactly: `{"ulid":"01JTESTULID0000000000000AB","status":"completed","transcript":"hello","request_id":"r1"}`)

```
3cdf20375c35afb4a6a328103f98c3581363fce45dd83598fba377d9361df4e9
```

Python reference:

```python
import hmac, hashlib, time, json, requests

secret = b"test-secret"
body = json.dumps({"ulid": ulid, "status": "completed", "transcript": text},
                  ensure_ascii=False, separators=(",", ":")).encode("utf-8")
ts = str(int(time.time()))
sig = hmac.new(secret, ts.encode() + b"." + body, hashlib.sha256).hexdigest()
requests.post(callback_url, data=body, headers={
    "Content-Type": "application/json",
    "X-ViewTec-Timestamp": ts,
    "X-ViewTec-Signature": sig,
})
```

Verifying our outbound call (constant-time compare):

```python
expected = hmac.new(secret, f"{ts}.{ulid}.{callback_url}".encode(), hashlib.sha256).hexdigest()
ok = hmac.compare_digest(expected, request.headers["X-ViewTec-Signature"]) and abs(time.time() - int(ts)) <= 300
```

---

## 6. Security requirements for the AI team

1. Verify the signature **and** timestamp window before reading the audio or doing any work.
2. Use **constant-time** comparison.
3. **Do not trust `callback_url` blindly** (SSRF risk): only POST to hosts on an allow-list we agree on (`api.viewtec.com`, `staging-api.viewtec.com`).
4. Do not log secrets, signatures, or full transcripts at INFO level (transcripts may contain patient/customer data). Delete audio after processing.
5. Rotate the secret on request; support two active secrets during rotation if possible.

---

## 7. Step-by-step delivery plan

| # | Step | Owner | Done when |
|---|---|---|---|
| 1 | Review this document; answer all questions in Section 9 | AI team | Written answers received |
| 2 | Exchange `AI_HMAC_SECRET` out-of-band (staging first) | Both | Both sides confirm receipt |
| 3 | AI team implements signature verification using Test vector A | AI team | Vector A passes |
| 4 | AI team implements webhook signing using Test vector B | AI team | Vector B matches byte-for-byte |
| 5 | AI team exposes `POST /v1/transcriptions` per Section 3 (sync **or** async) | AI team | `curl` with a signed sample returns the agreed response |
| 6 | We set `AI_DRIVER=http`, `AI_BASE_URL`, `AI_HMAC_SECRET` on staging | ViewTec | Config deployed |
| 7 | Connectivity test: our server → AI (health/auth check), AI → our webhook via **ngrok** (`callback_url` points to the tunnel) | Both | Both directions return 2xx |
| 8 | End-to-end: record a 10 s Arabic and a 10 s English clip in the frontend | Both | Status goes `queued → processing → completed` with correct text |
| 9 | Negative tests (Section 8 checklist) | Both | All pass |
| 10 | Load/latency check: 20 concurrent 60 s clips | AI team | Agreed p95 latency met |
| 11 | Production secret + URL exchange, IP allow-list, `FEATURE_VOICE=true` | Both | Production smoke test passes |

---

## 8. Acceptance checklist (no-mismatch gate)

- [ ] Test vectors A and B reproduced exactly.
- [ ] Wrong signature → `401`, no processing started.
- [ ] Timestamp 10 minutes old → `401`.
- [ ] Same `ulid` submitted twice → one job, one callback.
- [ ] `audio/webm;codecs=opus`, `audio/mp4`, `audio/wav`, `audio/mpeg`, `audio/ogg` all transcribe.
- [ ] 25 MB / 120 s boundary files accepted; over-limit → `422`.
- [ ] Arabic text round-trips with correct UTF-8 and a valid signature.
- [ ] `failed` callback delivered for unintelligible audio (`status=failed` + `error`).
- [ ] Webhook retried after a simulated `503` from our side, with a **new** timestamp.
- [ ] Replaying the identical webhook request returns `409` (expected, not an error).
- [ ] Callback arrives within the agreed SLA (Section 9, Q3).

---

## 9. Confirmed AI Team Answers & Architectural Decisions

All 10 integration questions have been reviewed and mutually locked with the AI team:

| # | Topic | Confirmed Decision | ViewTec Backend Status |
|---|---|---|---|
| **Q1** | Sync vs Async | **Asynchronous (202 Accepted + webhook callback).** Returns `202 {"request_id": "..."}` immediately. | Implemented: `ForwardAudioToAi` handles async 202 response, saves `ai_request_id`, moves status to `processing`. |
| **Q2** | Endpoint & Part Names | **Accepted as proposed:** `POST /v1/transcriptions` with parts `audio`, `ulid`, `language`, `context`, `callback_url`. | Implemented & verified against Test Vector A. |
| **Q3** | Processing SLA & Sweeper | **SLA ≤ 60 s for 120 s clip** (typical GPU processing 4–12 s). Sweeper timeout set to **120 s**. | Implemented: `voice:timeout-stale` console command runs every minute; marks stuck jobs `failed`. |
| **Q4** | Egress IP Allow-list | Interim: rely on TLS + HMAC-SHA256 signature verification. Static IPs provided when GPU instance is deployed. | Implemented: `AI_WEBHOOK_ALLOWED_IPS` optional in `.env`. |
| **Q5** | Arabic Dialects & Script | Plain UTF-8 text as spoken (Egyptian & MSA), no diacritics, light natural punctuation, **Western digits (0–9)**. | Accepted: Stored directly in `voice_transcriptions.transcript`. |
| **Q6** | Timestamps / Confidence | Not returned. Webhook schema returns plain string `transcript`. | Accepted: Schema validated. |
| **Q7** | Code-switching & Medical Terms | Latin script preserved as spoken. AI team pre-loads custom `glossary.json`. | Provided: Starter `glossary.json` generated and attached in Section 11. |
| **Q8** | Concurrency / Rate Limits | ≤ 20 uploads/min per user accepted without 429 throttling. | Enforced by Laravel rate limiting (`throttle:60,1`). |
| **Q9** | URLs & Health Check | Health endpoint: `GET /health` (`200 {"status": "ok", "ready": true}`). Staging URL TBD. | Ready for URL configuration in `AI_BASE_URL`. |
| **Q10** | Secret Rotation | Dual-secret zero-downtime rotation (`AI_HMAC_SECRET` + `AI_HMAC_SECRET_PREVIOUS`). | Implemented: Webhook accepts both primary and previous secret during rollover. |

---

## 10. Resolved Backend Items & Production Readiness

1. **Timeout Sweeper Implemented**:
   - Artisan command: `php artisan voice:timeout-stale --seconds=120`
   - Registered in `routes/console.php` to run `everyMinute()->withoutOverlapping()`.
   - Any transcription stuck in `queued` or `processing` for longer than 120 seconds is updated to `status = 'failed'` with `error = 'Transcription timed out after 120s waiting for AI processing callback.'`.
2. **Dual-Secret Zero-Downtime Rotation**:
   - Configured in `config/viewtec.php` via `AI_HMAC_SECRET` and `AI_HMAC_SECRET_PREVIOUS`.
   - Webhook controller tests against the primary key first, falling back to the previous key if set before returning `401 Unauthorized`.
3. **Payload & Replay Security**:
   - `5-minute` timestamp tolerance window.
   - Nonce replay cache (`voice:webhook:nonce:...`) returning `409 Conflict` on duplicate submissions.

---

## 11. Starter Domain Glossary (`storage/app/ai/glossary.json`)

To ensure zero spelling mismatches on medical devices, surgical platforms, and Egyptian eye centers, pre-load this glossary into your post-processing pipeline:

```json
{
  "version": "1.0",
  "domain": "Ophthalmology & Surgical Medical Equipment",
  "brands": [
    "NovaVision", "OptoMed", "ClearLine", "Keratek", "LaserOne",
    "Zeiss", "Alcon", "Topcon", "Nidek", "Heidelberg Engineering", "Bausch + Lomb", "Haag-Streit"
  ],
  "viewtec_products": [
    { "sku": "VT-OCT-V8", "model": "NovaVision OCT-V8", "brand": "NovaVision", "aliases": ["OCT-V8", "NovaVision OCT", "spectral-domain OCT"] },
    { "sku": "VT-PHA-PSX", "model": "PhacoSurg Pro X", "brand": "NovaVision", "aliases": ["PhacoSurg", "Pro X", "Phaco unit"] },
    { "sku": "VT-RET-RCD", "model": "RetinaCam Duo", "brand": "NovaVision", "aliases": ["RetinaCam", "Duo fundus camera"] },
    { "sku": "VT-BIO-USB", "model": "UltraScan Biometer", "brand": "OptoMed", "aliases": ["UltraScan", "optical biometer"] },
    { "sku": "VT-PER-CLP", "model": "ClearLine Perimeter", "brand": "ClearLine", "aliases": ["ClearLine", "visual field perimeter"] },
    { "sku": "VT-TOP-SK7", "model": "SlideKerat Topographer", "brand": "Keratek", "aliases": ["SlideKerat", "corneal topographer"] },
    { "sku": "VT-CON-PT200", "model": "Phaco Tips & Cartridges Pack", "brand": "NovaVision", "aliases": ["PT-200 tips", "phaco tips"] },
    { "sku": "VT-SUR-YV5", "model": "YAG Laser Vitreolysis Unit", "brand": "LaserOne", "aliases": ["YAG Laser", "Vitreolysis Unit"] },
    { "sku": "VT-SVC-PM12", "model": "Annual PM Contract", "brand": "NovaVision", "aliases": ["PM Contract", "Preventive Maintenance"] }
  ],
  "competitor_products": [
    { "brand": "Zeiss", "model": "Cirrus 6000", "aliases": ["Cirrus"] },
    { "brand": "Alcon", "model": "Centurion", "aliases": ["Centurion Vision System"] },
    { "brand": "Alcon", "model": "Constellation", "aliases": ["Constellation Vision System"] },
    { "brand": "Topcon", "model": "Triton+", "aliases": ["DRI OCT Triton"] },
    { "brand": "Topcon", "model": "Maestro2", "aliases": ["Maestro 2"] },
    { "brand": "Nidek", "model": "RS-330", "aliases": ["RS-330 Retina Scan Duo"] },
    { "brand": "Heidelberg Engineering", "model": "Spectralis", "aliases": ["Spectralis OCT"] },
    { "brand": "Bausch + Lomb", "model": "Stellaris", "aliases": ["Stellaris PC"] },
    { "brand": "Haag-Streit", "model": "Lenstar", "aliases": ["Lenstar LS 900"] }
  ],
  "medical_and_clinical_terms": [
    "Phacoemulsification", "Phaco", "OCT", "OCT-A", "Spectral-domain OCT", "Swept-source OCT",
    "Fundus", "Fluorescein Angiography", "FA", "Optical Biometry", "Biometer", "Visual Field",
    "Perimeter", "Perimetry", "Keratometry", "Topography", "Corneal Topographer", "Placido ring",
    "Vitreolysis", "Posterior Capsulotomy", "YAG Laser", "IOL (Intraocular Lens)", "Toric IOL",
    "Multifocal IOL", "SITA-Fast", "Axial resolution", "Anterior segment", "Posterior segment",
    "Active fluidics", "CryptonTune", "Cataract", "Glaucoma", "Retina", "Cornea", "Oculoplasty",
    "Refraction", "LASIK", "Diopter", "IOP (Intraocular Pressure)", "Pachymetry"
  ],
  "egypt_centers_and_hospitals": [
    "Magrabi Eye Center — Heliopolis", "Magrabi Eye Center — Maadi", "Magrabi Eye Center — Mohandessin",
    "Dar El Oyoun — Nasr City", "Dar El Oyoun — Dokki", "Al Watany Eye Hospital — Mohandessin",
    "Rod El Farag Eye Hospital", "Nour El Horreya Eye Clinic — Dokki", "Horus Laser & Eye Center — Maadi",
    "Mansoura University Eye Hospital", "Tanta Eye Care Center", "Kasr Al Ainy Eye Subspecialty Hospital",
    "Research Institute of Ophthalmology", "Asyut University Eye Hospital", "Alexandria University Eye Hospital"
  ]
}
```

---

## 12. Local Integration & Ngrok Testing Guide

Before deploying to the staging/production VPS, test the full asynchronous loop locally:

### Step 1: Start Laravel and Queue Worker
In terminal 1:
```bash
php artisan serve --port=8000
```
In terminal 2:
```bash
php artisan queue:listen --queue=ai,default
```

### Step 2: Expose Local Backend via Ngrok
In terminal 3:
```bash
ngrok http 8000
```
Note the HTTPS forwarding URL (e.g. `https://9a1b-41-233-10-5.ngrok-free.app`).

### Step 3: Configure Environment Variables
In your local `.env`:
```ini
AI_DRIVER=http
AI_BASE_URL=http://localhost:5000       # or the AI team's local/dev server address
AI_HMAC_SECRET=local-shared-test-secret
FEATURE_VOICE=true
```

In the AI service's configuration:
```ini
AI_HMAC_SECRET=local-shared-test-secret
CALLBACK_ALLOWED_HOSTS=ngrok-free.app,viewtec.com
```

### Step 4: End-to-End Test Run
1. Upload an audio clip via POST `/api/v1/voice/transcriptions`:
   ```bash
   curl -X POST http://127.0.0.1:8000/api/v1/voice/transcriptions \
     -H "Authorization: Bearer <TOKEN>" \
     -F "audio=@sample_note.webm;type=audio/webm" \
     -F "context=visits.notes" \
     -F "duration_ms=12000"
   ```
   *Response:* `202 Accepted` with `data.id` (ULID).

2. Laravel queue worker runs `ForwardAudioToAi` which sends `POST /v1/transcriptions` to the AI service with:
   - Header `X-ViewTec-Signature` and `X-ViewTec-Timestamp`
   - Form field `callback_url=https://9a1b-41-233-10-5.ngrok-free.app/api/v1/webhooks/ai/transcriptions`

3. AI service processes the audio and dispatches the callback:
   - POSTs to `callback_url` with payload `{ "ulid": "...", "status": "completed", "transcript": "...", "request_id": "..." }` signed with `X-ViewTec-Signature`.

4. Check transcription status:
   ```bash
   curl http://127.0.0.1:8000/api/v1/voice/transcriptions/<ULID> \
     -H "Authorization: Bearer <TOKEN>"
   ```
   *Response:* `status: "completed"`, `transcript: "..."`.
