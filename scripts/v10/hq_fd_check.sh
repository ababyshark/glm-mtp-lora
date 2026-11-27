#!/bin/bash
# hqueue fd check: which trainer ranks hold h_row dump files open (mmap)
for p in $(pgrep -f v10_trainer | head -6); do
  n=$(ls -l /proc/$p/fd 2>/dev/null | grep -c h_row)
  echo "PID $p  hrow_open_fd=$n"
done
echo "---LOG-TAIL---"
tail -n 5 /data/v104/glm-mtp-lora/logs/v104_train_95.log
echo "---HQUEUE-LINES---"
grep -c hqueue /data/v104/glm-mtp-lora/logs/v104_train_95.log
