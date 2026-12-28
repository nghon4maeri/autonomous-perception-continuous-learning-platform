#!/usr/bin/env bash
# Start scripts/collect_sensor_signals.py as a service of the user: now, at every login, and again after a crash.
#
#   scripts/install_signal_collector.sh kitti_0926      # the vehicle, a file in configs/fusion without .yaml
#   systemctl --user status apcl-signal-collector       # journalctl --user -u apcl-signal-collector
#   scripts/install_signal_collector.sh --remove
#
# It runs with the Python of the environment that is active now. Metrics: http://127.0.0.1:9107/metrics
# It stops at logout, unless `loginctl enable-linger` was called once.
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
NAME=apcl-signal-collector.service
UNIT="${XDG_CONFIG_HOME:-$HOME/.config}/systemd/user/$NAME"

if [ "${1:-}" = --remove ]; then
  systemctl --user disable --now "$NAME" || true
  rm -f "$UNIT"
  systemctl --user daemon-reload
  exit
fi

RIG="${1:?the vehicle, a file in configs/fusion without .yaml}"
[[ "$RIG" =~ ^[A-Za-z0-9_-]+$ && -f "$REPO/configs/fusion/$RIG.yaml" ]] || { echo "error: no configs/fusion/$RIG.yaml" >&2; exit 1; }
[ -f "$REPO/.env" ] || { echo "error: no .env, run scripts/init_dev_env.py" >&2; exit 1; }
PYTHON="$(command -v python)"
"$PYTHON" -c "import confluent_kafka, pandas, pyarrow, prometheus_client, scipy" || { echo "error: $PYTHON lacks the libraries, activate the environment of the project" >&2; exit 1; }
case "$REPO$PYTHON" in *[[:space:]%\|\&\\]*) echo "error: the path of the project or of Python has a character that systemd reads differently" >&2; exit 1 ;; esac

mkdir -p "$(dirname "$UNIT")"
sed -e "s|@REPO@|$REPO|g" -e "s|@PYTHON@|$PYTHON|g" -e "s|@RIG@|$RIG|g" "$REPO/configs/systemd/$NAME" > "$UNIT"
systemctl --user daemon-reload
systemctl --user enable "$NAME"
systemctl --user restart "$NAME"
systemctl --user --no-pager --lines=0 status "$NAME"
