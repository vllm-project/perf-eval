"""Print the PIDs of every process below a PID, one per line.

Usage: python3 lib/descendant_pids.py <pid>
"""

import os
import sys

children = {}
for pid in filter(str.isdigit, os.listdir("/proc")):
    try:
        # "pid (comm) state ppid ...": comm may hold spaces and parens.
        with open(f"/proc/{pid}/stat", errors="replace") as f:
            ppid = f.read().rsplit(")", 1)[1].split()[1]
    except (OSError, IndexError):
        continue  # it exited
    children.setdefault(ppid, []).append(pid)

todo = [sys.argv[1]]
while todo:
    for pid in children.get(todo.pop(), []):
        print(pid)
        todo.append(pid)
