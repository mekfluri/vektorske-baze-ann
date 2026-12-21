import os
import sys

# omogućava "import ann_bench" i "import app" kada se pytest pokrene iz korena projekta
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
