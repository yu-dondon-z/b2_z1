#!/usr/bin/env python3
"""Read-only stage VD15 Isaac Play. Explicit checkpoint; no optimizer/export."""
from play_vd12_checked import main

if __name__ == '__main__':
    raise SystemExit(main(version=15))
