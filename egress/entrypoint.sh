#!/bin/sh
# Start squid in the foreground. The certificate database the sinkhole signs per-host certificates into
# is created on first start (it lives in the container: a recreated proxy starts a new one, which is fine).
set -e
[ -f /etc/squid/sinkhole/ca.pem ] && [ -f /etc/squid/sinkhole/ca.key ] || {
  echo "no sandbox CA in /etc/squid/sinkhole: run egress/make-ca.sh on the host first" >&2; exit 3; }
if [ ! -d /var/lib/squid/ssl_db ]; then
  mkdir -p /var/lib/squid
  /usr/lib/squid/security_file_certgen -c -s /var/lib/squid/ssl_db -M 16MB
  chown -R proxy:proxy /var/lib/squid
fi
chown proxy:proxy /var/log/squid 2>/dev/null || true
# a container restarted after the VM stopped keeps the old /run/squid.pid; the new squid is PID 1 again, so
# it would take that file for a running instance ("Squid is already running") and exit. Nothing else runs here.
rm -f /run/squid.pid
exec squid -N -f /etc/squid/squid.conf
