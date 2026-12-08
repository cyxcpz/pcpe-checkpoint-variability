"""Assemble historical layout in a NEW directory; never launches training."""
from pathlib import Path
import argparse,shutil
p=argparse.ArgumentParser();p.add_argument('--variant',choices=['C3','H7_H9'],required=True);p.add_argument('--data',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
root=Path(__file__).resolve().parent
assert a.data.is_dir(), 'Provide downloaded Linemod_preprocessed directory'
assert (a.data/'models/models_info.yml').is_file(), 'Missing model metadata'
assert not a.output.exists(), 'Choose a new runtime directory'
a.output.mkdir(parents=True)
shutil.copytree(root/'code',a.output/'code');shutil.copy2(root/'split.json',a.output/'split.json')
if a.variant=='H7_H9':
 shutil.copytree(root/'code_H7_H9_lib',a.output/'code/lib',dirs_exist_ok=True)
src=root/'scripts'/('c3_training' if a.variant=='C3' else 'retrain_complete')
shutil.copytree(src,a.output/'scripts')
(a.output/'code/datasets/linemod/Linemod_preprocessed').symlink_to(a.data.resolve(),target_is_directory=True)
print('Prepared',a.output.resolve(),'; no model was run. Checkpoint files must be obtained separately.')
