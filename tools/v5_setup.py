"""Restore V5 four-view training inputs and optionally regenerate local visual grids."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
A = ROOT / 'data/v5'
W = ROOT / 'work'
O = ROOT / 'outputs'
GRID = (60, 84, 768)


def restore():
    manifest = json.loads((A/'sha256.json').read_text())
    for name, digest in manifest.items():
        if hashlib.sha256((A/name).read_bytes()).hexdigest() != digest:
            raise ValueError(name)
    for name in manifest:
        src = A/name
        if name == 'LICENSE.md' or name.endswith('.glb'):
            dst = W/'rocket'/name
        elif name == 'v4.pt':
            dst = O/'semantic_v4/best.pt'
        elif name in ('labels.npz', 'v4_keep.npz'):
            dst = W/'semantic_v4'/name
        elif 'order' in name or 'weights' in name:
            dst = W/'v4_data_audit'/name
        else:
            dst = W/'semantic_v5'/name
        if 'weights' in name or name == 'keep.npz':
            dst = dst.with_suffix('.npy')
        dst.parent.mkdir(parents=True, exist_ok=True)
        if dst.exists():
            if dst.suffix == '.npy':
                same = np.array_equal(np.load(dst), np.load(src)['data'])
            elif dst.suffix == '.npz':
                with np.load(dst) as old, np.load(src) as new:
                    same = all(np.array_equal(old[k], new[k]) for k in new.files)
            else:
                same = dst.read_bytes() == src.read_bytes()
            if not same:
                raise ValueError(f'Conflicting file, use a clean checkout: {dst}')
        elif dst.suffix == '.npy':
            np.save(dst, np.load(src)['data'])
        else:
            shutil.copyfile(src, dst)
    jobs = W/'semantic_proto/jobs.json'
    jobs.parent.mkdir(exist_ok=True)
    ref = ROOT/'data/manifests/v4_jobs.json'
    if not jobs.exists():
        shutil.copyfile(ref, jobs)
    if json.loads(jobs.read_bytes()) != json.loads(ref.read_bytes()):
        raise ValueError(jobs)


def check():
    sys.path[:0] = [str(O/'factorial_v5'), str(O/'semantic_v5')]
    import dataset as ds
    import train_main as train
    import torch
    model = train.Model()
    model.load_state_dict(torch.load(O/'semantic_v4/best.pt', map_location='cpu', weights_only=True))
    assert np.array_equal(ds.lab['names'], train.names)
    assert np.array_equal(ds.lab['source_rows'][:ds.N], np.load(A/'v4_keep.npz')['keep'])
    assert np.array_equal(ds.lab['source_rows'][:ds.N], np.load(A/'order.npz')['source_rows'])
    extra = np.load(A/'extra_order.npz')['ids']
    for name, count in [('weights', ds.N), ('extra_weights', len(extra))]:
        a = np.load(W/f'v4_data_audit/{name}.npy')
        assert a.shape == (count, 240, train.K) and np.isfinite(a).all()
    motions = {r['id']: ROOT/r['file'] for r in json.loads((ROOT/'data/manifests/motions.json').read_bytes())}
    for i, c in enumerate(ds.recipes):
        assert motions[c['id']].is_file() and (W/'rocket'/(c['wear']+'.glb')).is_file()
        if i < ds.L:
            assert c['id'] == ds.lab['ids'][i]
    for key in ('extra', 'back', 'sides'):
        z = np.load(A/f'{key}.npz')
        assert np.array_equal(z['ids'], extra if key == 'extra' else extra[z['source']])
    print('V5 verified:', len(ds.trainrows), ds.D-ds.N, ds.L-ds.D, flush=True)
    return ds, motions


def rebuild(ds, motions, smoke):
    import cv2
    import torch
    sys.path[:0] = [str(ROOT/'checkpoint'), str(O/'temporal_v5/native'), str(O/'rgb'), str(O/'scale10k')]
    from prepare import pack, v
    from lens import curtain
    from native_gl import Renderer
    import reproduce
    encoder = reproduce.core()
    renderer = Renderer(indoor=False)
    (W/'jepa/probe').mkdir(parents=True, exist_ok=True)
    (W/'sixh/motion').mkdir(parents=True, exist_ok=True)

    @torch.inference_mode()
    def grid(c):
        mid = c['id']
        raw = W/f'sixh/motion/{mid}.raw'
        if not raw.exists():
            tracks, end, _ = v.read(motions[mid].read_bytes())
            frames = pack(tracks, end+1)
            assert frames.dtype == np.float32 and frames.shape[1] == 87 and np.isfinite(frames).all()
            frames.tofile(raw.with_suffix('.tmp'))
            raw.with_suffix('.tmp').replace(raw)
        bg = W/f"rgb/portrait{c['bgseed']}_bg.png"
        if not bg.exists():
            image = curtain(c, np.random.default_rng(c['bgseed']), False)
            if not cv2.imwrite(str(bg), image):
                raise IOError(bg)
        rgb = renderer.render(c)
        z = reproduce.features_rgb(encoder, rgb)[0].cpu().numpy()
        assert z.shape == GRID and z.dtype == np.float16 and np.isfinite(z).all() and z.std(dtype='f') > .1
        return z

    try:
        if smoke:
            import train_main as train
            model = train.Model().cuda().eval()
            model.load_state_dict(torch.load(O/'semantic_v4/best.pt', map_location='cpu', weights_only=True))
            for key in ('base', 'extra', 'back', 'sides'):
                z = grid(ds.recipes[ds.keys.index(key)])
                with torch.no_grad():
                    pred = model(torch.from_numpy(z[None]).cuda())[0]
                assert torch.isfinite(pred).all()
                print(key, tuple(pred.shape), flush=True)
            return
        for i, dst in enumerate(ds.vj):
            if not dst.exists():
                tmp = dst.with_suffix('.tmp.npy')
                np.save(tmp, grid(ds.recipes[i]))
                tmp.replace(dst)
            assert np.load(dst, mmap_mode='r').size == int(np.prod(GRID))
            if i % 25 == 0:
                print('base', i, ds.L, flush=True)
        for key in ('extra', 'back', 'sides'):
            dst = ds.V/f'{key}.npy'
            recipes = json.loads((O/'semantic_v5'/('recipes.json' if key == 'extra' else key+'.json')).read_bytes())
            assert np.array_equal([c['id'] for c in recipes], np.load(A/f'{key}.npz')['ids'])
            shape = (len(recipes), *GRID)
            if not dst.exists():
                tmp = dst.with_suffix('.tmp.npy')
                out = np.lib.format.open_memmap(tmp, 'w+', dtype='float16', shape=shape)
                for i, c in enumerate(recipes):
                    out[i] = grid(c)
                    if i % 25 == 0:
                        print(key, i, len(recipes), flush=True)
                out.flush()
                del out
                tmp.replace(dst)
            assert np.load(dst, mmap_mode='r').shape == shape
    finally:
        renderer.close()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=['check', 'smoke', 'features'], default='check', nargs='?')
    args = parser.parse_args()
    restore()
    dataset, files = check()
    if args.mode != 'check':
        rebuild(dataset, files, args.mode == 'smoke')
