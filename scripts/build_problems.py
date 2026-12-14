"""Write the 11 textbook models into problems/<nn>_<name>/ as solver input files."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from simplex_ip.textbook_models import build_all

if __name__ == "__main__":
    print("Writing problem folders:")
    build_all()
