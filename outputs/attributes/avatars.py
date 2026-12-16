"""Acquire additional adult rigged assets from the pinned Rocketbox tree and export in Blender."""
import json, hashlib, sys
from pathlib import Path
W=Path(__file__).resolve().parents[2]/'work'
root=W/'rocket'
tree=json.loads((W/'Microsoft-Rocketbox.json').read_text())
assert tree['sha']=='0943055db6ec570bcef9f2c8b41c9e5467c808f9'
def model(key):
    if key in {'06','10','16'}:
        raise ValueError('Excluded garment')
    return ('Male' if key.startswith('m') else 'Female')+'_Adult_'+key[-2:]
def acquire(keys):
    from concurrent.futures import ThreadPoolExecutor
    import requests,time
    def get(item):
        key,r=item
        f=root/'additional'/key/Path(r['path']).name
        f.parent.mkdir(exist_ok=True,parents=True)
        for t in range(3):
            try:
                content=f.read_bytes() if f.exists() else requests.get(
                    'https://raw.githubusercontent.com/microsoft/Microsoft-Rocketbox/'+tree['sha']+'/'+r['path'], timeout=50).content
                if hashlib.sha1(f'blob {len(content)}\0'.encode()+content).hexdigest()!=r['sha']:
                    raise ValueError(f'Invalid blob {len(content)}')
                if not f.exists(): f.write_bytes(content)
                return
            except Exception as e:
                if t==2: print('failed',r['path'],e,flush=True)
                else: time.sleep(2**t)
    jobs=[(k,r) for k in keys for r in tree['tree'] if
          r['path'].startswith('Assets/Avatars/Adults/'+model(k)+'/') and
          r['path'].endswith(('/'+model(k)+'.fbx','_color.tga'))]
    print('assets',len(jobs),flush=True)
    with ThreadPoolExecutor(5) as pool: list(pool.map(get,jobs))

def export(keys):
    import bpy
    for key in keys:
        model(key)
        d=root/'additional'/key
        if (root/(key+'.glb')).exists(): continue
        bpy.ops.wm.read_factory_settings(use_empty=True)
        bpy.ops.import_scene.fbx(filepath=str(d/(model(key)+'.fbx')),use_anim=False)
        for m in bpy.data.materials:
            if not m.users: continue
            m.use_nodes=True
            nodes=m.node_tree.nodes
            nodes.clear()
            link=m.node_tree.links.new
            out=nodes.new('ShaderNodeOutputMaterial')
            p=nodes.new('ShaderNodeBsdfPrincipled')
            p.inputs['Roughness'].default_value=.85
            tx=nodes.new('ShaderNodeTexImage')
            texture=d/(m.name+'_color.tga')
            if not texture.is_file():
                texture,=d.glob('*_'+m.name.split('_')[-1]+'_color.tga')
            tx.image=bpy.data.images.load(str(texture))
            if tx.image.size[0]>1024: tx.image.scale(1024,1024)
            link(tx.outputs[0],p.inputs['Base Color'])
            if 'opacity' in m.name:
                link(tx.outputs[1],p.inputs['Alpha'])
                m.blend_method='CLIP'
                m.alpha_threshold=.45
            link(p.outputs[0],out.inputs[0])
        bpy.ops.export_scene.gltf(filepath=str(root/(key+'.glb')),export_animations=False,
            export_image_format='AUTO',export_format='GLB')
if __name__=='__main__':
    if '--' in sys.argv: export(sys.argv[sys.argv.index('--')+1:])
    else: acquire(sys.argv[1:])
