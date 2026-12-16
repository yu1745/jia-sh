"""Expose loose legacy files in the local layout. No cache payload goes into Git."""
from pathlib import Path
from vmd_library import ROOT, link
from sources import allowed
from snapshot import digest
import json

def main():
    work=ROOT/'work'
    total=0
    for folder in (work,work/'vmdpool'):
        for src in folder.iterdir():
            if not src.is_file() or allowed(src):continue
            ext=src.suffix.lower()
            if ext in {'.pt','.onnx'}:base='artifacts/legacy'
            elif ext in {'.npz','.npy','.bin','.csv','.html','.log','.err','.png','.jpg','.mp4','.txt'}:base='cache/legacy'
            else:continue
            link(src,ROOT/base/src.relative_to(work))
            total+=1
    models=[]
    for folder in ('jepa','resnext_probe'):
        f=work/folder/'model.safetensors'
        if not f.exists():continue
        dst=ROOT/'artifacts/pretrained'/folder/f.name
        link(f,dst)
        models.append(dict(path=dst.relative_to(ROOT).as_posix(),sha256=digest(dst)))
    if models:
        (ROOT/'artifacts/pretrained/index.json').write_text(json.dumps(models,indent=2),encoding='utf8')
    print(total,'loose files and',len(models),'pretrained weights mapped')
if __name__=='__main__':main()
