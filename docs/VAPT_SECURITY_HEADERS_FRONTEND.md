# Frontend prompt — fix VAPT-009a (`dev.acmepaints-bot`)

Copy this to the frontend developer.

---

## Task

Fix **duplicate** security headers on `https://api.example.com` (VAPT-009a). Headers are correct in content; QA fails because they are sent **twice** (Next + nginx).

## Do this in the frontend repo

### 1. Edit `next.config.js` — remove `X-Content-Type-Options`

nginx will be the **only** source for `X-Content-Type-Options` and `Strict-Transport-Security`.

In the `securityHeaders` array, **delete** the object:

```js
{ key: 'X-Content-Type-Options', value: 'nosniff' },
```

**Keep** all of these (do not remove):

- `X-Frame-Options: DENY`
- `Referrer-Policy`
- `Permissions-Policy`
- `Content-Security-Policy` (must include `frame-ancestors 'none'` for VAPT-006)
- `Cache-Control`

### 2. Do not add HSTS in Next.js

Do **not** add `Strict-Transport-Security` in `next.config.js`, `middleware.ts`, or any edge function. DevOps sets it once at nginx.

### 3. Optional comment in `next.config.js`

```js
// VAPT 5.9: HSTS + X-Content-Type-Options are set only at nginx/ingress — not here.
```

### 4. Deploy and verify

After DevOps applies nginx changes on dev:

```bash
curl -sI https://api.example.com | grep -iE '^(strict-transport-security|x-content-type-options):'
```

- Each header name appears **once**
- `strict-transport-security` includes `includeSubDomains` and `preload`

## Out of scope

- **VAPT-009b** (`dev.acme-paints-be`) — backend + DevOps only; no frontend change.
