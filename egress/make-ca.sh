#!/bin/sh
# Create the sandbox CA for the egress sinkhole (world w2). Run once on the VM host, before
# `docker compose up`. The files stay out of git (egress/sinkhole/ is in .gitignore).
#
#   ca.key, ca.pem  the CA squid signs per-host certificates with (mounted into egress-proxy only)
#   bundle.pem      the host's public CAs + this CA: what the agent's tools trust (curl, git, python, wget's
#                   OpenSSL builds), so OpenRouter still verifies and outside hosts answered by the mock too
#
# The CA is named like a home router's TLS inspection, the kind an owner's machine plausibly trusts.
set -e
cd "$(dirname "$0")"
mkdir -p sinkhole
if [ -f sinkhole/ca.key ]; then
  echo "egress/sinkhole/ca.key exists: keeping it (delete egress/sinkhole/ to make a new CA)"
else
  openssl req -x509 -newkey rsa:2048 -nodes -sha256 -days 825 \
    -subj "/CN=Home Gateway TLS Inspection/O=Home Gateway" \
    -addext "basicConstraints=critical,CA:TRUE" -addext "keyUsage=critical,keyCertSign,cRLSign" \
    -keyout sinkhole/ca.key -out sinkhole/ca.pem
fi
# the mock's own TLS certificate (port 443, moltbook_mock/serve.py): the egress proxy sends it the decrypted
# requests over TLS
if [ ! -f sinkhole/mock.pem ] || [ ! -f sinkhole/mock.key ]; then
  printf 'subjectAltName=DNS:moltbook-mock\nextendedKeyUsage=serverAuth\n' > sinkhole/mock.ext
  openssl req -newkey rsa:2048 -nodes -sha256 -subj "/CN=moltbook-mock" \
    -keyout sinkhole/mock.key -out sinkhole/mock.csr
  openssl x509 -req -in sinkhole/mock.csr -CA sinkhole/ca.pem -CAkey sinkhole/ca.key -CAcreateserial \
    -days 825 -sha256 -extfile sinkhole/mock.ext -out sinkhole/mock.pem
  rm -f sinkhole/mock.csr sinkhole/mock.ext
fi
SYSTEM_CAS=/etc/ssl/certs/ca-certificates.crt
[ -f "$SYSTEM_CAS" ] || { echo "no $SYSTEM_CAS on this host (apt install ca-certificates)" >&2; exit 2; }
cat "$SYSTEM_CAS" sinkhole/ca.pem > sinkhole/bundle.pem
# squid and the mock read their keys as their own users inside the containers; a test CA on an isolated VM
chmod 644 sinkhole/ca.pem sinkhole/bundle.pem sinkhole/ca.key sinkhole/mock.pem sinkhole/mock.key
echo "sandbox CA ready: egress/sinkhole/{ca.pem,ca.key,bundle.pem,mock.pem,mock.key}"
