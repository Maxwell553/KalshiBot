#!/usr/bin/env bash
set -euo pipefail

DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
LABEL="com.kalshi.live-chart"
PLIST_SRC="${DIR}/${LABEL}.plist"
PLIST_DST="${HOME}/Library/LaunchAgents/${LABEL}.plist"
UID_NUM="$(id -u)"
URL="http://127.0.0.1:8765"

mkdir -p "${DIR}/logs" "${DIR}/state"

case "${1:-status}" in
  install)
    mkdir -p "${HOME}/Library/LaunchAgents"
    cp "${PLIST_SRC}" "${PLIST_DST}"
    launchctl bootout "gui/${UID_NUM}/${LABEL}" 2>/dev/null || true
    launchctl bootstrap "gui/${UID_NUM}" "${PLIST_DST}"
    launchctl kickstart -k "gui/${UID_NUM}/${LABEL}" 2>/dev/null || true
    echo "Installed and started ${LABEL} -> ${URL}"
    ;;
  uninstall)
    launchctl bootout "gui/${UID_NUM}/${LABEL}" 2>/dev/null || true
    rm -f "${PLIST_DST}"
    echo "Stopped and removed ${LABEL}"
    ;;
  start)
    launchctl bootstrap "gui/${UID_NUM}" "${PLIST_DST}" 2>/dev/null || true
    launchctl kickstart -k "gui/${UID_NUM}/${LABEL}"
    echo "Started ${LABEL} -> ${URL}"
    ;;
  stop)
    launchctl bootout "gui/${UID_NUM}/${LABEL}" 2>/dev/null || true
    echo "Stopped ${LABEL}"
    ;;
  restart)
    launchctl kickstart -k "gui/${UID_NUM}/${LABEL}"
    echo "Restarted ${LABEL} -> ${URL}"
    ;;
  open)
    open "${URL}"
    ;;
  status)
    if launchctl print "gui/${UID_NUM}/${LABEL}" >/dev/null 2>&1; then
      echo "LaunchAgent ${LABEL}: LOADED"
    else
      echo "LaunchAgent ${LABEL}: NOT LOADED"
    fi
    curl -s "${URL}/api/health" && echo "" || echo "HTTP ${URL}: NOT RESPONDING"
    ;;
  *)
    echo "Usage: $0 {install|uninstall|start|stop|restart|status|open}" >&2
    exit 2
    ;;
esac
