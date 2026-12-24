#!/usr/bin/env bash
# stamp.sh BENCH WORK.sh: what a rehearsal vouches for: the work script, and the client, helpers and settings it finds in BENCH
cat "$2" $(find "$1" -maxdepth 1 -type f \( -name '*.py' -o -name '*.sh' -o -name '*.env' \) | LC_ALL=C sort) | sha256sum | cut -c1-16
