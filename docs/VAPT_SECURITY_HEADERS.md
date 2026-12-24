# VAPT 5.9 — Security headers (dev / uat / prod)

Duplicate `Strict-Transport-Security` and `X-Content-Type-Options` fail VAPT when **nginx/ingress and the app both set the same headers**. Use **one owner per header class**.

## Split of responsibility (recommended)

| Header | nginx / ingress | Backend API (FastAPI) | Frontend (Next.js `next.config.js`) |
|--------|-----------------|----------------------|-------------------------------------|
| `Strict-Transport-Security` | **Yes** (once, full directive) | No when `SECURITY_EDGE_OWNS_TRANSPORT_HEADERS=true` | **No** (never in Next) |
| `X-Content-Type-Options` | **Yes** (once) | **Yes** (app always sets; nginx must not duplicate) | **No** (remove from Next) |
| `Content-Security-Policy` | No | **Yes** | **Yes** (HTML) |
| `X-Frame-Options` | No | **Yes** | **Yes** |
| `Referrer-Policy`, `Permissions-Policy`, `Cache-Control` | No | **Yes** | **Yes** |

Canonical edge values:

```http
Strict-Transport-Security: max-age=31536000; includeSubDomains; preload
X-Content-Type-Options: nosniff
```

---

## Backend deploy (`dev.acme-paints-be`)

Set in the API container / `.env` used on dev:

```env
SECURITY_EDGE_OWNS_TRANSPORT_HEADERS=true
```

Redeploy the API image that includes this middleware change. The app will still send CSP (no `unsafe-inline`), `X-Frame-Options: DENY`, referrer, permissions, and API `Cache-Control`.

Local / pytest without nginx: leave unset or `false` (default).

---

## DevOps — API host (`dev.acme-paints-be.acmeai.in`)

1. **Remove** all duplicate `add_header Strict-Transport-Security` and `add_header X-Content-Type-Options` from nested server/location blocks and any API gateway annotations (only one layer should emit each).
2. In the **single** `location` that `proxy_pass`es to the API upstream:

```nginx
proxy_hide_header Strict-Transport-Security;
proxy_hide_header X-Content-Type-Options;

add_header Strict-Transport-Security "max-age=31536000; includeSubDomains; preload" always;
add_header X-Content-Type-Options "nosniff" always;
```

3. Do **not** add HSTS or `nosniff` on a second proxy (ALB, API gateway, CDN) for the same host.
4. Verify:

```bash
curl -si -X POST https://api.example.com/api/auth/verify-otp \
  -H "Content-Type: application/json" \
  -d '{"phone_number":"0000000000","otp":"000000"}' | grep -iE '^(strict-transport-security|x-content-type-options|content-security-policy):'
```

Expect **one** `strict-transport-security`, **one** `x-content-type-options`, CSP **without** `unsafe-inline`.

---

## DevOps — Frontend host (`dev.acmepaints-bot.acmeai.in`)

1. Set HSTS and `X-Content-Type-Options` **once** at nginx/ingress (same two lines as above).
2. **Do not** add those headers in nested blocks or CDN for this vhost.
3. Next.js will continue to send CSP, `X-Frame-Options`, etc. from `next.config.js` — nginx must **not** duplicate those unless you centralize them (not required for current VAPT failures).

Verify:

```bash
curl -sI https://api.example.com | grep -iE '^(strict-transport-security|x-content-type-options):'
```

Each must appear **exactly once**; HSTS must include `preload`.

---

## Frontend repo changes

See `docs/VAPT_SECURITY_HEADERS_FRONTEND.md` (copy-paste prompt for the FE developer).
