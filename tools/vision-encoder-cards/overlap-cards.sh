#!/usr/bin/env bash
# Allow 600 seconds inside the card hold for the two matched service loads.
set -eu
cd "${PREFIX:?run inside the bench hold}"
summary="${VISION_CARD_OUT:-/out}/summary.txt"
export PYTHONPATH="$PREFIX/python:/bench/site:$PREFIX" PYTHONDONTWRITEBYTECODE=1
export LD_LIBRARY_PATH="$PREFIX/lib/sm70:/usr/local/cuda/lib64"
unset FNX_STAGE_SLOTS FNX_GRAPH_SLOTS
if sha256sum --check --status <<'PAYLOAD' && timeout --kill-after=5s 575s python3 tools/vision-encoder-cards/overlap_cards.py
1fbc02a895826248ed89e9cdebe7cdbc595206f93f8d34723e5f1d76ae68c1a7  tools/vision-encoder-cards/panel.py
476f23fa001b014cbbe60e9ebcf6ab82b0812d7c1c69b8f2d67ed1d4fb8a7b11  tools/vision-encoder-cards/overlap_cards.py
PAYLOAD
then
    exit 0
fi
printf '%s\n' 'VERDICT OVERLAP-COMPARISON NOT TESTED' 'SERVE vision.overlap_encode off' 'RUN OVERLAP INCOMPLETE' | tee -a "$summary"
exit 1
