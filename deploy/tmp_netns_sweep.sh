#!/bin/bash
# netns sweep on .57: find which network namespace holds a connection to .92 (0A64015C)
for entry in /proc/[0-9]*/ns/net; do
  pid=$(echo "$entry" | cut -d/ -f3)
  [ -d "/proc/$pid" ] || continue
  ino=$(readlink "/proc/$pid/ns/net" 2>/dev/null)
  [ -z "$ino" ] && continue
  echo "$ino" >> /tmp/netns_seen.txt
  echo "$ino $pid" >> /tmp/netns_pids.txt
done
sort -u /tmp/netns_seen.txt > /tmp/netns_uniq.txt
echo "total unique netns: $(wc -l < /tmp/netns_uniq.txt)"
while read -r ino; do
  pid=$(grep "^$ino " /tmp/netns_pids.txt | head -1 | awk '{print $2}')
  [ -z "$pid" ] && continue
  hits=$(nsenter -n -t "$pid" cat /proc/net/tcp /proc/net/tcp6 2>/dev/null | grep -c "0A64015C")
  if [ "$hits" -gt 0 ] 2>/dev/null; then
    echo "=== HIT: netns $ino (probe pid $pid) has $hits conns to .92 ==="
    nsenter -n -t "$pid" cat /proc/net/tcp /proc/net/tcp6 2>/dev/null | grep "0A64015C" | head -4
    # dump the processes visible from this netns's pid
    echo "--- processes in this netns (pids sharing $ino):"
    grep "^$ino " /tmp/netns_pids.txt | awk '{print $2}' | while read -r p; do
      echo "pid $p: $(tr '\0' ' ' < /proc/$p/cmdline 2>/dev/null | head -c 120)"
    done
  fi
done < /tmp/netns_uniq.txt
echo "sweep done"
rm -f /tmp/netns_seen.txt /tmp/netns_pids.txt /tmp/netns_uniq.txt
