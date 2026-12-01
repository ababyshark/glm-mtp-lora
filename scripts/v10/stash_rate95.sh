#!/bin/bash
# .95 stash rate: rank 28118 RSS over 60s + py-spy position
r1=$(ps -o rss= -p 28118 | tr -d ' ')
sleep 60
r2=$(ps -o rss= -p 28118 | tr -d ' ')
echo "rss1_KB=$r1 rss2_KB=$r2 delta_MB=$(( (r2-r1)/1024 ))"
py-spy dump --pid 28118 2>&1 | grep -m1 "v10_trainer.py:"
