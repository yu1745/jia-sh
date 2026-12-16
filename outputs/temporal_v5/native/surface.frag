#version 430
in vec3 vBind,nrm,world;
in vec2 tex;
flat in ivec2 tile;
uniform bool body,alpha,projectShadow;
uniform vec4 cut;
uniform vec3 tone,tint,light,keyDir,fillDir,eye;
uniform float ambient,power,rough;
uniform sampler2D skinTex;
out vec4 frag;
vec3 encodeRGB(vec3 x){
    return mix(12.92*x,1.055*pow(max(x,vec3(0)),vec3(1./2.4))-.055,greaterThan(x,vec3(.0031308)));
}
vec3 lit(vec3 n,vec3 v,vec3 l,vec3 albedo,float r){
    vec3 h=normalize(l+v);
    float nl=max(dot(n,l),0.),nv=max(dot(n,v),0.),nh=max(dot(n,h),0.),vh=max(dot(v,h),0.);
    float a=r*r*r*r;
    float gv=nl*sqrt(a+(1.-a)*nv*nv),gl=nv*sqrt(a+(1.-a)*nl*nl);
    float d=nh*nh*(a-1.)+1.;
    float spec=(.04+.96*exp2((-5.55473*vh-6.98316)*vh))*.5*a/(max(gv+gl,1.e-6)*d*d);
    return nl*(albedo+spec);
}
void main(){
    if(any(notEqual(ivec2(gl_FragCoord.xy)/ivec2(216,384),tile)))discard;
    if(projectShadow){frag=vec4(1);return;}
    vec4 diffuseColor=texture(skinTex,tex);
    if(body){
        diffuseColor.rgb*=tint;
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
    }
    vec3 n=normalize(nrm)*(gl_FrontFacing?1.:-1.);
    vec3 v=normalize(eye-world);
    vec3 irradiance=ambient*mix(vec3(.29177,.34191,.47932),vec3(1.),.5+.5*n.y);
    float r=body?rough:.91;
    vec3 c=irradiance*diffuseColor.rgb+light*power*(lit(n,v,keyDir,diffuseColor.rgb,r)+.36*lit(n,v,fillDir,diffuseColor.rgb,r));
    frag=vec4(encodeRGB(c/3.14159265),alpha?diffuseColor.a:1.);
}
