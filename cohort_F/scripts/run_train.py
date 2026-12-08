import sys,runpy,os
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import variant
sys.argv=['train.py']+sys.argv[1:]
runpy.run_path(str(Path(__file__).resolve().parent/'train.py'),run_name='__main__')
