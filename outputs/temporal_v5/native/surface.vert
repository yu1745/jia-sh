#version 430
layout(std430,binding=0) readonly buffer Skeleton {mat4 bones[];};
uniform int joints;
uniform mat4 vp;
uniform bool projectShadow,mirror;
uniform vec3 keyDir;
uniform bool body;
uniform vec4 cut;
in vec3 position,normal;
in vec2 uv;
in vec4 indices,weights;
out vec3 vBind,nrm,world;
out vec2 tex;
flat out ivec2 tile;
void main(){
    vec3 transformed=position;
    vBind=position;
    if(body){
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
    }
    ivec4 idx=ivec4(indices)+gl_InstanceID*joints;
    mat4 skin=bones[idx.x]*weights.x+bones[idx.y]*weights.y+bones[idx.z]*weights.z+bones[idx.w]*weights.w;
    world=(skin*vec4(transformed,1)).xyz;
    nrm=normalize(mat3(skin)*normal);
    tex=uv;
    vec3 projected=projectShadow?world-keyDir*world.y/keyDir.y:world;
    if(mirror)projected=world*vec3(1,-1,1);
    vec4 p=vp*vec4(projected,1);
    tile=ivec2(gl_InstanceID%20,gl_InstanceID/20);
    p.xy=(p.xy*vec2(1,-1)+(vec2(tile)*2+1-vec2(20,12))*p.w)/vec2(20,12);
    gl_Position=p;
}
