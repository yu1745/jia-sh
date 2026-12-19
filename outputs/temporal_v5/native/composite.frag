#version 430
uniform sampler2D image, shadows,reflection;
uniform float gloss;
uniform vec4 cam;
uniform vec2 axis;
uniform vec2 pivot;
uniform float strength;
layout(std430,binding=2) readonly buffer Feet {vec4 soles[];};
uniform int supportCount;
out vec4 pixel;
float shadowAt(vec2 xy,vec2 origin){
    return texture(shadows,(origin+clamp(xy,vec2(.5),vec2(215.5,383.5)))/vec2(4320,4608)).r;
}
void main(){
    ivec2 tile=ivec2(gl_FragCoord.xy)/ivec2(216,384);
    int id=tile.y*20+tile.x;
    vec2 origin=vec2(tile)*vec2(216,384);
    vec2 uv=gl_FragCoord.xy-origin;
    vec4 background=texture(image,uv/vec2(216,384));
    vec3 c=background.rgb;
    float dy=uv.y-192.;
    if(dy>0. && background.a<1.){
        float depth=cam.y*cam.z/dy;
        vec2 lateral=vec2(axis.y,-axis.x);
        vec2 hit=pivot+lateral*(uv.x-108.)*depth/cam.z+axis*(cam.x-depth);
        float contact=0.;
        for(int j=0;j<supportCount;j++){
            vec3 pt=soles[supportCount*id+j].xyz;
            pt.y=max(pt.y,0.);
            vec2 d=hit-pt.xz;
            float sq=dot(d,d);
            contact=max(contact,.45*exp(-sq*234.-pt.y*26.)+.21*exp(-sq*37.-pt.y*7.));
        }
        float weight=1.-background.a;
        float s=0.,r=0.;
        if(weight>0.){
            float radius=clamp(1.6+.038*(uv.y-248.),1.3,4.);
            for(int i=-2;i<=2;i++)for(int j=-2;j<=2;j++){
                vec2 mirror=uv+vec2(i,j)*vec2(2.,3.);
                r+=texture(reflection,(origin+clamp(mirror,vec2(.5),vec2(215.5,383.5)))/vec2(4320,4608)).r;
                s+=shadowAt(uv+vec2(i,j)*radius*.83,origin)*exp(-.38*float(i*i+j*j));
            }
        }
        c*=1.-weight*strength*min(1.,s*.126);
        c*=1.-gloss*r*.04*weight*exp(-abs(depth-cam.x)*1.12);
        c*=1.-contact*weight;
    }
    pixel=vec4(c,1);
}
