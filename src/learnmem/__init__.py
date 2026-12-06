"""Learning assistant with user-controlled persistent memory.

Mem0 reads these variables when it is imported, so they are set before any import of it. Its
usage telemetry is switched off, and its working directory is kept out of the home directory.
"""

import os

os.environ["MEM0_TELEMETRY"] = "False"
os.environ.setdefault("MEM0_DIR", os.path.join(os.environ.get("MEM_DATA_DIR", "var"), "mem0"))
