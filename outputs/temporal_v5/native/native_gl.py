"""Headless native OpenGL on Windows. One instanced draw per primitive for 240 frames."""
import sys,time,math,queue,threading
from pathlib import Path
import cv2
import numpy as np
from rig import Rig,unit
from rooms import Indoor
from contact import align_targets
HERE=Path(__file__).resolve().parent
PROJECT=HERE.parents[2]
WORK=PROJECT/'work'
sys.path.insert(0,str(PROJECT/'cache/runs/native_render/deps'))
import moderngl as gl
clock=time.perf_counter

def color(v):
    x=np.array([v>>16,(v>>8)&255,v&255])/255.
    return tuple(np.where(x<=.04045,x/12.92,((x+.055)/1.055)**2.4))

def camera(c):
    theta=c['theta']
    forward=np.array([math.sin(theta),0,math.cos(theta)])
    pivot=c['offset']*np.array([forward[2],0,-forward[0]])
    eye=pivot+c['distance']*forward+[0,c['height'],0]
    z=unit(eye-pivot-[0,c['aim'],0]);x=unit(np.cross([0,1,0],z))
    view=np.eye(4);view[:3,:3]=np.stack([x,np.cross(z,x),z]);view[:3,3]=-view[:3,:3]@eye
    f=1/math.tan(math.radians(c['fov'])/2)
    a,b=.01,90.
    proj=np.array([[f*384/216,0,0,0],[0,f,0,0],[0,0,(b+a)/(a-b),2*a*b/(a-b)],[0,0,-1,0]])
    return tuple(eye),(proj@view).T.astype('f').tobytes()

def motion(c):
    data=np.fromfile(WORK/f"sixh/motion/{int(c['id'])}.raw",'f',count=240*87,offset=int(c['start'])*348).reshape(240,87)
    for k in (10,53,80):data[:,k:k+3]-=np.asarray(c['delta'])/.105
    return data

class Renderer:
    def __init__(self,*,indoor=True):
        g=self.g=gl.create_standalone_context(require=430)
        self.device=g.info['GL_RENDERER']
        self.size=(4320,4608)
        self.program=g.program(vertex_shader=(HERE/'surface.vert').read_text(),fragment_shader=(HERE/'surface.frag').read_text())
        quad="""#version 430
            void main(){gl_Position=vec4((gl_VertexID==1?3.:-1.),(gl_VertexID==2?3.:-1.),0.,1.);}"""
        self.indoor=Indoor(g,self.size,quad) if indoor else None
        self.bgprog=g.program(vertex_shader=quad,
            fragment_shader="""#version 430
            uniform sampler2D image;
            out vec4 pixel;
            void main(){pixel=texture(image,gl_FragCoord.xy/vec2(216,384));}""")
        self.bgvao=g.vertex_array(self.bgprog,[])
        self.ms=g.framebuffer([g.renderbuffer(self.size,4,samples=4)],g.depth_renderbuffer(self.size,samples=4))
        self.atlas=g.texture(self.size,4)
        self.fb=g.framebuffer([self.atlas])
        self.pack=g.compute_shader((HERE/'pack.comp').read_text())
        self.pixels=g.buffer(reserve=240*384*224*3)
        # Keep shader writes in VRAM even when the driver migrates the readback buffer.
        self.staging=g.buffer(reserve=self.pixels.size,dynamic=True)
        self.bones=g.buffer(reserve=240*100*64,dynamic=True)
        self.cache={};self.bg=None
        self.g.front_face='cw'
        self.g.blend_func=gl.SRC_ALPHA,gl.ONE_MINUS_SRC_ALPHA

    def load(self,key):
        if key in self.cache:return self.cache[key]
        if key not in ('01','02','03','04','05','07','08','09','11','12','13','14','15','17',
                       'm01','m04','m08','m12'):raise ValueError(key)
        rig=Rig(WORK/'rocket'/(key+'.glb'));d=rig.data
        items=[]
        for p in d['meshes'][0]['primitives']:
            a=p['attributes']
            vertices=np.column_stack([rig.access(a[k]) for k in ('POSITION','NORMAL','TEXCOORD_0','JOINTS_0','WEIGHTS_0')]).astype('f')
            vertices[:,12:]/=vertices[:,12:].sum(1,keepdims=True)
            indices=rig.access(p['indices']).astype('u4')
            vao=self.g.vertex_array(self.program,[(self.g.buffer(vertices.tobytes()),'3f 3f 2f 4f 4f','position','normal','uv','indices','weights')],self.g.buffer(indices.tobytes()))
            mat=d['materials'][p['material']]
            num=mat['pbrMetallicRoughness']['baseColorTexture']['index']
            img=d['images'][d['textures'][num]['source']]
            pix=cv2.imdecode(np.frombuffer(rig.view(img['bufferView']),'u1'),cv2.IMREAD_UNCHANGED)
            pix=cv2.cvtColor(pix,cv2.COLOR_BGR2RGBA if pix.shape[2]==3 else cv2.COLOR_BGRA2RGBA)
            tex=self.g.texture((pix.shape[1],pix.shape[0]),4,pix,internal_format=0x8c43)
            tex.build_mipmaps()
            items.append(('body' in mat['name'],mat.get('alphaMode')=='BLEND',tex,vao))
        self.cache[key]=rig,items
        return rig,items

    def render(self,c,*,data=None,stride=1):
        if not isinstance(stride,int) or stride<=0 or 240%stride:raise ValueError('Stride must divide 240')
        count=240//stride
        if c.get('cut') is not None or c.get('shift') is not None:raise ValueError('Only full-frame recipes are supported')
        t=clock()
        key=c['wear'];rig,items=self.load(key)
        if data is None:data=motion(c)
        if data.shape!=(240,87) or not np.isfinite(data).all():raise ValueError('Bad motion buffer')
        if self.indoor:data,_=align_targets(rig,data)
        mat=rig.matrices(data)
        if self.indoor:
            self.indoor.setup(c,rig,mat,data,stride=stride)
        else:
            im=cv2.imread(str(WORK/f"rgb/portrait{int(c['bgseed'])}_bg.png"))
            if im is None:raise FileNotFoundError(c['bgseed'])
            im=cv2.cvtColor(im,cv2.COLOR_BGR2RGB)
            size=(im.shape[1],im.shape[0])
            if self.bg is None or self.bg.size!=size:
                if self.bg is not None:self.bg.release()
                self.bg=self.g.texture(size,3)
            self.bg.write(im);self.bg.build_mipmaps()
        t1=clock()
        g=self.g;p=self.program
        self.bones.write(np.ascontiguousarray(mat[::stride]))
        self.bones.bind_to_storage_buffer(0)
        eye,vp=camera(c)
        p['vp'].write(vp);p['eye'].value=eye
        p['joints'].value=len(rig.joints)
        p['cut'].value=(float(c['sleeve']) or 1.,float(c['pants']),.369 if key=='07' else .091,float(c['black']))
        p['tone'].value=color({'01':0xce9276,'07':0xc2876c,'08':0xc18a6b}.get(key,0xffffff))
        p['tint'].value=color(c['tint']);p['light'].value=color(c['light'])
        p['ambient'].value=c['ambient'];p['power'].value=c['key'];p['rough'].value=c['rough']
        x=math.cos(c['az'])*5;z=math.sin(c['az'])*5
        p['keyDir'].value=tuple(unit(np.array([x,6,z])))
        p['fillDir'].value=tuple(unit(np.array([-x,2,-z])))
        if self.indoor:
            self.indoor.draw(self.ms,p,items,count=count)
        else:
            self.ms.use();self.ms.depth_mask=True;self.ms.clear()
            g.enable_only(0);self.bg.use(0);self.bgvao.render(vertices=3)
        g.enable_only(gl.DEPTH_TEST)
        for body,alpha,tex,vao in items:
            p['body'].value=body;p['alpha'].value=alpha
            tex.use(0)
            if alpha:
                g.enable(gl.BLEND);g.enable(gl.CULL_FACE);self.ms.depth_mask=False
                for side in ('front','back'):
                    g.cull_face=side;vao.render(instances=count)
                self.ms.depth_mask=True;g.enable_only(gl.DEPTH_TEST)
            else:vao.render(instances=count)
        g.copy_framebuffer(self.fb,self.ms)
        self.atlas.use(0)
        self.pixels.bind_to_storage_buffer(1)
        self.pack.run(7,48,count)
        g.memory_barrier()
        t2=clock()
        out=np.empty((count,384,224,3),dtype='u1')
        g.copy_buffer(self.staging,self.pixels,size=out.nbytes)
        self.staging.read_into(out,size=out.nbytes)
        self.times=np.array([t1-t,t2-t1,clock()-t2])*1000
        return out

    def close(self):
        self.cache.clear()
        self.g.release()

def render(syn,recipes,store,*,provider=None):
    """Bounded producer. The OpenGL context belongs to its thread."""
    if not syn:return
    q=queue.Queue(1)
    stop=threading.Event()
    def send(item):
        while not stop.is_set():
            try:q.put(item,timeout=.2);return
            except queue.Full:pass
    def draw():
        try:
            renderer=Renderer()
            try:
                for i in syn:
                    if stop.is_set():break
                    c=recipes[i]
                    send((i,renderer.render(c,data=None if provider is None else provider(c))))
            finally:renderer.close()
        except BaseException as e:send(e)
    worker=threading.Thread(target=draw,daemon=True)
    worker.start()
    try:
        for i in syn:
            result=q.get(timeout=180)
            if isinstance(result,BaseException):raise result
            assert result[0]==i
            store(*result)
    finally:
        stop.set();worker.join()
