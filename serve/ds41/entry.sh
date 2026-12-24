#!/bin/bash
# In hold.sh's container: work.sh, killed if hold.sh's end of the pipe closes.
exec 3<&0
( cat <&3 > /dev/null; echo "[entry] hold.sh is gone: stopping"; kill -KILL -1 ) &
watch=$!
cd "$PREFIX"
source /out/env.sh
bash /out/work.sh < /dev/null
rc=$?
kill $watch 2>/dev/null
exit $rc
