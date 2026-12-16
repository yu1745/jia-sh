#version 430
in vec3 local,norm;
flat in vec3 paint;
flat in int kind;
uniform vec4 room;
uniform float seed,level,side;
uniform int style;
out vec4 frag;
float hash(vec2 p){
    vec3 p3=fract(vec3(p.xyx)*vec3(.1031,.103,.0973));
    p3+=dot(p3,p3.yzx+33.33+seed*.002);
    return fract((p3.x+p3.y)*p3.z);
}
float noise(vec2 p){
    vec2 k=floor(p),a=fract(p);a=a*a*(3.-2.*a);
    return mix(mix(hash(k),hash(k+vec2(1,0)),a.x),mix(hash(k+vec2(0,1)),hash(k+1.),a.x),a.y);
}
float grid(float v,float width){
    float a=abs(fract(v+.5)-.5);
    return 1.-smoothstep(width,width+max(.001,fwidth(v)),a);
}
float sky(vec2 p){
    float j=floor(p.x*1.72);
    float v=.56+hash(vec2(j,seed))*1.36;
    return mix(.76+.08*hash(vec2(j,1.))+.065*step(.5,fract(6.*p.x))*step(.4,fract(6.*p.y)),
               1.,smoothstep(v-.035,v+.035,p.y));
}
void main(){
    vec3 q=local;float h=q.y;
    bool floorFace=h<.0001 && norm.y>.95;
    vec2 uv=abs(norm.y)>.9?q.xz:(abs(norm.x)>.9?q.zy:q.xy);
    vec3 c=paint;
    float fleck=hash(floor(uv*380.))-.5;
    float uneven=noise(uv*2.7)+.42*noise(uv*13.)+.22*noise(uv*35.)-.82;
    float dst=room.z-q.z;
    float light=1.;
    if(kind==12){
        c*=.81+.28*noise(uv*16.)+.075*fleck;
    }else if(kind==13){
        frag=vec4(c*(.91+.045*fleck+.07*cos(uv.x*16.)),1.);return;
    }else if(kind==1){
        vec2 st=uv;
        if(!floorFace)st=st.yx;
        float pl=st.x*5.9;
        float run=st.y*.6+hash(vec2(floor(pl),2.));
        float r=hash(floor(vec2(pl,run)));
        float g=noise(vec2(st.x*135.+r*50.+2.*noise(st*1.7),st.y*2.5));
        c*=.93+.13*r+.115*(g-.48)+.055*fleck;
        c*=1.-.094*max(grid(pl,.004),grid(run,.0008));
    }else if(kind==2){
        vec2 a=uv*vec2(3.05,9.3);
        a.x+=.5*mod(floor(a.y),2.);
        float v=hash(floor(a));
        c*=.81+.35*v+.12*uneven+.13*fleck;
        c=mix(c,vec3(.69,.65,.59)+fleck*.08,.84*max(grid(a.x,.009),grid(a.y,.029)));
    }else if(kind==3){
        float trees=noise(uv*3.)+.33*noise(uv*18.)+.13*noise(uv*59.);
        vec3 col=mix(vec3(.94,.97,.99),vec3(.585,.77,.91),smoothstep(.6,4.,h));
        col*=sky(uv);
        col=mix(col,vec3(.48,.62,.44)+.39*trees,.62*(1.-smoothstep(.8,1.75,h))*smoothstep(.45,.88,trees));
        frag=vec4(col,1);return;
    }else if(kind==4){
        frag=vec4(c,1);return;
    }else if(kind==5){
        c*=1.+uneven*.062+.095*fleck;
        c*=1.-.11*max(grid(uv.x*1.28,.0015),grid(uv.y*1.28,.0015));
        c+=.07*pow(abs(sin(uv.x*5.+uv.y*1.3+1.6*noise(uv*1.8))),35.);
    }else if(kind==6){
        frag=vec4(c*(.85+.11*noise(uv*.74)+.025*fleck+.05*h),1);return;
    }else if(kind==7){
        vec2 a=uv+vec2(0.,-.25);
        float j=mod(floor((uv.x+.75)/1.50),3.);
        vec2 p=vec2(mod(a.x+.75,1.5)-.75,a.y-1.42);
        vec3 clr=vec3(.88,.81,.70);
        if(length(p-vec2(.02*j,.19))<.32)clr=c;
        if(p.y<sin(p.x*4.+j)*.14-.12)clr=vec3(.33,.4,.37);
        if(p.y<cos(p.x*3.+j)*.12-.29)clr=vec3(.15,.21,.23);
        c=clr+fleck*.045;
    }else if(kind==8){
        c*=1.+.085*fleck+.05*uneven;
    }else if(kind==10){
        c*=.94+.08*hash(vec2(floor(uv.x*14.),4.))-.41*grid(uv.x*14.,.052);
    }else{
        float k=kind==9?.105:.027;
        c*=1.+k*(fleck+.77*uneven);
    }
    light*=.77+.225*max(dot(norm,normalize(vec3(-.4,.74,-.45))),0.);
    if(floorFace){
        light=1.-.19*exp(-max(0.,dst)*2.)-.08*exp(-(4.2-abs(q.x))*3.);
        light*=.98+.055*noise(uv*.35);
        if(style<=2){
            vec2 sun=vec2(q.x-.37*dst,2.77-.54*dst);
            float pattern=(1.-.8*grid(sun.x*1.48,.028))*(1.-.83*grid(sun.y,.025));
            pattern*=smoothstep(.08,.35,sun.y)*smoothstep(.15,.85,dst);
            light*=.90+.17*pattern;
            c+=vec3(.135,.138,.14)*smoothstep(-.4,1.2,q.z)*(.8+.2*cos(q.x*4.2));
        }
        if(style==3)c+=.145*vec3(.46,.61,.92)*pow(.5+.5*cos(q.x*3.83+3.14),4.)*exp(-.38*dst);
        if(style==0 || style==2 || style==4 || style==7){
            vec2 pot=style==0?vec2(1.75,.8):style==2?vec2(1.36,.78):style==4?vec2(-2.15,.87):vec2(1.8,.71);
            vec2 a=vec2(q.x*side,dst)-pot;
            light*=1.-.41*exp(-17.*dot(a,a));
        }
        if(style==6){
            float line=max(1.-smoothstep(.02,.031,abs(q.z+1.27)),1.-smoothstep(.02,.031,abs(length(q.xz)-1.8)));
            c=mix(c,vec3(.93,.88,.79),.87*line);
        }
        if(style==4||style==5||style==7){
            float x=(style==4?-.65:style==5?.8:-.56)*side;
            c*=1.-.21*exp(-pow(abs(dst-.68)*2.1,2.)-pow(abs(q.x-x)*.74,2.));
        }
    }else{
        light*=1.-.19*exp(-max(h,0.)*4.)-.12*exp(-max(room.w-h,0.)*5.);
        light+=.10*exp(-abs(dst)*1.5);
        if(style==3)c+=vec3(.06,.085,.16)*pow(.5+.5*cos(uv.x*3.83+3.14),4.);
        if(style==5||style==7){
            float x=abs(mod(uv.x+.75,1.5)-.75);
            light+=.21*exp(-x*x*10.)*smoothstep(.25,2.7,h);
        }
    }
    c*=level*light;
    c*=1.-.075*dot(gl_FragCoord.xy/vec2(432,768)-.5,gl_FragCoord.xy/vec2(432,768)-.5);
    frag=vec4(c,floorFace?0.:1.);
}
