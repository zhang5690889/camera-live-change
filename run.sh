#!/usr/bin/env bash
cd "$(dirname "$0")"
( sleep 3; open http://127.0.0.1:8765 2>/dev/null || xdg-open http://127.0.0.1:8765 2>/dev/null ) &
exec .venv/bin/python -m camlive.app "$@"
