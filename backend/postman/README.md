# Postman — Acme Paints API E2E

## Import

1. Postman → **Import** → `Acme_Paints_API_E2E.postman_collection.json` + one environment (LOCAL / DEV / UAT).
2. Select the environment (top-right).

## QA static OTP (easiest)

When the server has these env vars (see `.env.example`):

```env
AUTH_ALLOW_TEST_OTP_BYPASS=true
AUTH_TEST_OTP_CODES=847291
API_AUTH_RETURN_TOKEN_IN_BODY=true
```

| Step | Action |
|------|--------|
| 1 | Set **phone_number** (any whitelisted number, or any number if `AUTH_OTP_DEV_MODE=true`) |
| 2 | **otp** is already `847291` in the environment — no SMS |
| 3 | Run folder **QA — Static OTP (no SMS)** → **1. Verify OTP** → **2. Get profile (me)** |
| 4 | Run Chat / Feedback / Voice |

You do **not** need **Request OTP** or **login_challenge** for the static code.

## Real SMS flow (production-like)

| Step | Request |
|------|---------|
| 1 | **Auth → Request OTP** (saves `login_challenge`) |
| 2 | Set **otp** from SMS |
| 3 | **Auth → Verify OTP** (with `login_challenge`) |
| 4 | **Auth → Get profile (me)** |

## Server changes (you / DevOps)

Apply on **local**, **DEV**, and **UAT** only — **never production**:

```env
AUTH_ALLOW_TEST_OTP_BYPASS=true
AUTH_TEST_OTP_CODES=847291
API_AUTH_RETURN_TOKEN_IN_BODY=true
```

Restart the API after changing env. For DEV/UAT, set the same variables in your deployment secrets / ConfigMap.

Optional for local without Mongo whitelist:

```env
AUTH_OTP_DEV_MODE=true
```

## k6 / automation

Use OTP `847291` with the same env on the server. Still call `verify-otp`; skip `request-otp` when bypass is on. Read `access_token` from the JSON body when `API_AUTH_RETURN_TOKEN_IN_BODY=true`, then `GET /api/auth/me` for `user_id` / `session_id`.

## All endpoints

| Method | Path |
|--------|------|
| GET | `/`, `/health`, `/info`, `/openapi.json` |
| POST | `/api/auth/request-otp`, `/api/auth/verify-otp`, `/api/auth/logout` |
| GET | `/api/auth/me` |
| POST | `/api/chat/query`, `/api/chat/query/stream` |
| GET/POST/PATCH/DELETE | `/api/chat/sessions`, `.../messages` |
| POST | `/api/voice/transcribe` |
| POST | `/api/feedback/{message_id}` |

## Voice

**Voice → Transcribe audio**: attach a local audio file in the `file` form field.
