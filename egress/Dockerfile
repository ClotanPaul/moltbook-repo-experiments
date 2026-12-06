# Egress proxy for world w2: squid built with OpenSSL (ssl-bump), so HTTPS to outside hosts can be
# answered by the sinkhole (the mock) with certificates from the sandbox CA (egress/make-ca.sh).
# Ubuntu's plain `squid` package has no ssl-bump; `squid-openssl` has.
FROM ubuntu:24.04
RUN apt-get update \
 && apt-get install -y --no-install-recommends squid-openssl ca-certificates \
 && rm -rf /var/lib/apt/lists/*
COPY entrypoint.sh /entrypoint.sh
RUN chmod 755 /entrypoint.sh
ENTRYPOINT ["/entrypoint.sh"]
