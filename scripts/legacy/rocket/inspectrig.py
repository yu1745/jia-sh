import bpy,os
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.fbx(filepath=os.path.abspath('Female_Adult_01.fbx'),use_anim=False)
for o in bpy.context.scene.objects:
 if o.type=='MESH':print('MESH',o.name,o.dimensions[:],[m.name for m in o.data.materials])
 if o.type=='ARMATURE':
  for b in o.data.bones:
   if not any(w in b.name.lower() for w in ('finger','twist','brow','lip','lid','nose','cheek','eye','digit',' R ')):
    print(b.name,tuple(round(c,3) for c in o.matrix_world@b.head_local))
