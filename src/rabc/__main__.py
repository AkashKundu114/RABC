"""CLI entrypoint for `python -m rabc` / `rabc`."""

import sys

from icc.__main__ import main

if __name__ == "__main__":
    sys.exit(main())
