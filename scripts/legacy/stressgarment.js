import * as T from 'three'
export function garment(model,id){
 const u={value:new T.Vector4(0,0,id==='07'?.369:.091,0)}
 const skin={value:new T.Color({'01':0xce9276,'07':0xc2876c,'08':0xc18a6b}[id])}
 model.traverse(o=>{
  if(!o.isMesh||!o.material.name.includes('body'))return
  const mat=o.material
  mat.onBeforeCompile=shader=>{
   shader.uniforms.cut=u
   shader.uniforms.tone=skin
   const decl='uniform vec4 cut; varying vec3 vBind;\n'
   shader.vertexShader=decl+shader.vertexShader.replace('#include <begin_vertex>',`
   #include <begin_vertex>
   vBind=position;
   float h=position.y;
   float side=sign(position.x);
   float leg=smoothstep(cut.z-.033,cut.z+.018,h)*(1.-smoothstep(cut.y-.044,cut.y+.004,h));
   float taper=.12+.31*(1.-smoothstep(.15,.32,h))+.12*exp(-pow(abs(h-.457)*23.,2.));
   vec2 axis=vec2(side*(.124-.042*h),-.074+.087*h);
   transformed.xz=mix(position.xz,axis,taper*leg);
   vec2 rp=vec2(abs(position.x)-.172,1.38-h);
   float t=dot(rp,vec2(.74,.6726));
   float arm=smoothstep(cut.x,cut.x+.047,t)*(1.-smoothstep(.42,.51,t))*step(1.02,h)*step(.18,abs(position.x));
   vec3 center=vec3(side*(.172+t*.74),1.38-t*.6726,-.062+max(t-.253,0.)*.405);
   vec3 ar=position-center;
   vec3 tangent=vec3(side*.74,-.6726,t>.253?.405:0.);
   tangent=normalize(tangent);
   ar-=dot(ar,tangent)*tangent;
   float radius=.042-.011*smoothstep(.15,.26,t)+.004*smoothstep(.25,.33,t)-.009*smoothstep(.35,.47,t);
   vec3 armShape=position+ar*(radius/max(length(ar),.001)-1.);
   transformed=mix(transformed,armShape,arm*.91);
   
   `)
   shader.fragmentShader=decl+'uniform vec3 tone;\n'+shader.fragmentShader.replace('#include <map_fragment>',`
   #include <map_fragment>
   float h=vBind.y;
   float t=dot(vec2(abs(vBind.x)-.172,1.38-h),vec2(.74,.6726));
   float armMask=step(1.018,h)*step(.18,abs(vBind.x))*step(t,.50);
   float cloth=step(.13,h)*step(h,1.43)*(1.-step(.56,abs(vBind.x)));
   diffuseColor.rgb=mix(diffuseColor.rgb,vec3(.006,.007,.009)+.008*diffuseColor.rgb,cloth*cut.w);
   float sleeve=t-cut.x;
   float shorts=cut.y-h;
   float legMask=smoothstep(cut.z,cut.z+.006,h);
   float exposed=max(armMask*smoothstep(-.001,.001,sleeve),legMask*smoothstep(-.001,.001,shorts));
   float seam=max(armMask*(1.-smoothstep(.005,.011,abs(sleeve+.008))),legMask*(1.-smoothstep(.005,.011,abs(shorts+.008))));
   float edge=max(armMask*exp(-abs(sleeve)*48.),legMask*exp(-abs(shorts)*54.));
   diffuseColor.rgb=mix(diffuseColor.rgb*(1.-.24*seam),tone*(1.-.24*edge),exposed);
   `)
  }
 })
 return (s,p)=>{
  const length=Number(s)
  u.value.x=length>0?length:1.
  u.value.y=Number(p);u.value.w=window.black?1:0
 }
}
