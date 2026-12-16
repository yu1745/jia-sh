"""Drop only redundant, byte-verified temporary feature chunks generated here."""
from pathlib import Path
import numpy as np
W=Path(__file__).resolve().parents[2]/'work'/'semantic_v5'
total=0
for name,folder in [('extra',''),('back','back_view'),('sides','sides_view'),('paired','paired_test')]:
    path=W/f'{name}.npy'
    if not path.exists():continue
    dest=np.load(path,mmap_mode='r')
    for i,x in enumerate(dest):
        f=W/folder/'cache'/f'{i}.npy'
        if not f.exists():continue
        assert f.resolve().is_relative_to(W.resolve()) and not f.is_symlink()
        assert np.array_equal(x,np.load(f))
        total+=f.stat().st_size
        f.unlink()
print('verified duplicate MiB',round(total/2**20,2))
