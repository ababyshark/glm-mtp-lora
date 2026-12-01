#!/bin/bash
# stash rate: measure rank-0 RSS growth over 60s + py-spy position
r1=$(ps -o rss= -p 2188 | tr -d ' ')
sleep 60
r2=$(ps -o rss= -p 2188 | tr -d ' ')
echo "rss1_KB=$r1 rss2_KB=$r2 delta_MB=$(( (r2-r1)/1024 )) rate_MB_per_min=$(( (r2-r1)/61440 * 60 ))"
py-spy dump --pid 2188 2>&1 | grep -m1 "v10_trainer.py:"
