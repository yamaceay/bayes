"""`python -m bayesq`: the same as the bayesq command."""
import sys

from ._cli import main

sys.exit(main())
