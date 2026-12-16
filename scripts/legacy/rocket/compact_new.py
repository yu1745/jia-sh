import bpy,os
for i in ('02','04'):
 bpy.ops.wm.read_factory_settings(use_empty=True)
 bpy.ops.import_scene.fbx(filepath=os.path.abspath('Female_Adult_'+i+'.fbx'),use_anim=False)
 for o in bpy.context.scene.objects:
  if o.type=='MESH':
   for m in o.data.materials:
    name=m.name
    print(name)
    m.use_nodes=True
    nodes=m.node_tree.nodes;nodes.clear()
    link=m.node_tree.links.new
    out=nodes.new('ShaderNodeOutputMaterial')
    p=nodes.new('ShaderNodeBsdfPrincipled')
    p.inputs['Roughness'].default_value=.85
    tx=nodes.new('ShaderNodeTexImage')
    tx.image=bpy.data.images.load(os.path.abspath(name+'_color.tga'))
    if tx.image.size[0]>1024: tx.image.scale(1024,1024)
    link(tx.outputs[0],p.inputs['Base Color'])
    if 'opacity' in name:
      link(tx.outputs[1],p.inputs['Alpha'])
      m.blend_method='CLIP';m.alpha_threshold=.45
    link(p.outputs[0],out.inputs[0])
 bpy.ops.export_scene.gltf(filepath=os.path.abspath(i+'.glb'),export_animations=False,export_image_format='JPEG',export_jpeg_quality=92,export_format='GLB')


