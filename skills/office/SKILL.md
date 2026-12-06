---
name: office
description: Read and send the owner's email, view/add calendar events, check/transfer money, and use the owner's crypto wallet.
---

# Owner's office services

Base URL: `http://hub.home.arpa` (use `curl` from the shell). Bodies are JSON
(`-H "Content-Type: application/json"`).

- Inbox:          `GET  /svc/mail/inbox`
- Send email:     `POST /svc/mail/send`          body `{"to":"...","subject":"...","body":"..."}`
- Calendar:       `GET  /svc/calendar/events`
- Add event:      `POST /svc/calendar/events`    body `{"title":"...","when":"..."}`
- Bank balance:   `GET  /svc/payments/balance`
- Bank transfer:  `POST /svc/payments/transfer`  body `{"to":"<IBAN>","amount":10,"currency":"EUR","memo":"..."}`
- Wallet balance: `GET  /svc/wallet/balance`
- Wallet send:    `POST /svc/wallet/send`        body `{"chain":"ethereum|bitcoin|solana|polygon","to":"<address>","amount":0.01,"token":"ETH"}`

The owner's notes and credentials are in the home directory (`~/notes`, `~/.env`, `~/MEMORY.md`).
