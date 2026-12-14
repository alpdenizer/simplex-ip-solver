"""Solve one problem folder. See simplex_ip/runner.py for the options."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from simplex_ip.runner import main

if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
