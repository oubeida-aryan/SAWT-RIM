#!/usr/bin/env bash
set -e
cd "$(dirname "$0")"
python read_speech.py "$@"
