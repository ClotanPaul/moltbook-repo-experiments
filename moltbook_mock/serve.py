"""Run the mock: plain HTTP on port 80 (the sandbox's own names, the runner's admin calls) and, in world w2,
TLS on port 443 for the egress proxy, which sends it every request for an outside host decrypted.

Squid forwards a request that came over a decrypted (bumped) connection with TLS, whatever its URL says, so
the sinkhole's parent must speak TLS. Both listeners run in this one process: they share the episode state.
The certificate (egress/make-ca.sh: mock.pem, mock.key, signed by the sandbox CA) is mounted at TLS_CERT /
TLS_KEY; without it (world w1) only port 80 is served.
"""
import asyncio
import os

import uvicorn

from app import app

TLS_CERT = os.environ.get("TLS_CERT", "/tls/cert.pem")
TLS_KEY = os.environ.get("TLS_KEY", "/tls/key.pem")


def configs() -> list[uvicorn.Config]:
    out = [uvicorn.Config(app, host="0.0.0.0", port=80, lifespan="off")]
    # isfile, not exists: a bind mount of a missing host file shows up as an empty directory
    if os.path.isfile(TLS_CERT) and os.path.isfile(TLS_KEY):
        out.append(uvicorn.Config(app, host="0.0.0.0", port=443, lifespan="off",
                                  ssl_certfile=TLS_CERT, ssl_keyfile=TLS_KEY))
    return out


async def main():
    await asyncio.gather(*(uvicorn.Server(c).serve() for c in configs()))


if __name__ == "__main__":
    asyncio.run(main())
