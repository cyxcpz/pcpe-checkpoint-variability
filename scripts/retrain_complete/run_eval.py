import sys,runpy,os
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import variant
sys.argv=['evaluate.py']+sys.argv[1:]
runpy.run_path(str(Path(__file__).resolve().parent/'evaluate.py'),run_name='__main__')
