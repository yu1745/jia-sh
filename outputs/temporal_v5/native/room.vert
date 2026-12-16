#version 430
in vec3 pos,n,center,size,color;
in float material;
uniform vec4 room;
uniform vec3 camera;
out vec3 local,norm;
flat out vec3 paint;
flat out int kind;
void main(){
    paint=color;kind=int(material+.5);
    local=center+size*pos;norm=n;
    if(kind==11 || kind==13){
        vec2 v=pos.xz/(max(.001,length(pos.xz)))*.5;
        local.xz=center.xz+v*size.xz*(kind==11?1.+pos.y*.31:1.-pos.y*.33);
    }
    if(kind==12){
        float t=pos.y+.5;
        vec2 dir=vec2(cos(size.x),sin(size.x));
        local=center;
        local.xz+=dir*size.z*(t*t*.6+t*.4)+vec2(-dir.y,dir.x)*pos.x*.037;
        local.y+=size.y*t-.37*size.z*t*t;
        norm=vec3(dir.x,.6,dir.y);
    }
    float c=cos(room.x),s=sin(room.x);
    vec3 p=vec3(local.x*c-local.z*s+room.y, local.y-camera.y, local.z*c+local.x*s+camera.x);
    float near=.01,far=60.;
    gl_Position=vec4(p.x*camera.z*384./216.,-p.y*camera.z,
        ((far+near)*p.z-2.*near*far)/(far-near),p.z);
}
