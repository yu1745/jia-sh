"""Deterministic, metric interiors. Room coordinates: x right, y up, z into the room."""
from pathlib import Path
import math,hashlib
import numpy as np
from contact import ground
HERE=Path(__file__).parent
STYLES=('loft','ballet','oak','studio','living','gallery','gym','lounge')

def setting(c):
    # No label or motion ID enters scene selection. A window keeps a fixed room.
    seed=int.from_bytes(hashlib.blake2b(f"rooms-v1-{c['seed']}-{c['bgseed']}-{c['theta']:.6f}".encode(),
                                      digest_size=8).digest(),'little')
    return c.get('room',STYLES[seed%len(STYLES)]),seed

def rgb(code):
    return ((code>>16)/255,((code>>8)&255)/255,(code&255)/255)

def cube():
    corners=np.array([[a,b,c] for a in (-.5,.5) for b in (-.5,.5) for c in (-.5,.5)])
    result=[]
    for axis in range(3):
        for sign in (-1,1):
            p=corners[corners[:,axis]==sign*.5]
            normal=np.zeros(3);normal[axis]=sign
            result.extend([(*p[i],*normal) for i in (0,1,2,1,3,2)])
    return np.array(result,'f')
CUBE=cube()
# Material selectors for the room fragment shader.
PAINT,WOOD,BRICK,GLASS,GLOW,STONE,PANEL,PRINT,FABRIC,CEMENT,SLATS=range(11)

def scene(c):
    style,seed=setting(c)
    rng=np.random.default_rng(seed)
    rand=rng.uniform
    pick=lambda seq:seq[int(rng.integers(len(seq)))]
    angle=rand(-.32,.32)
    shift=rand(-.56,.56)
    side=pick([-1,1])
    back=rand(1.95,3.55)
    height=rand(2.85,3.7)
    if style in ('loft','gallery','gym'):height+=.56
    light=rand(.9,1.08)
    oak=pick([0xBC895D,0xC79467,0xA77851,0xC79E78])
    ivory=pick([0xE2DFD7,0xE6DED4,0xE3E4DF,0xCACBC4])
    graphite=0x252930
    dark=0x171C22
    wall=ivory;ceil=0xE9E6DE;floor=oak;surface=WOOD;finish=PAINT
    accent=pick([0x9DE4FF,0xFAA778,0xE8DBAF,0xDC85D7])
    items=[]
    def box(x,y,z,w,h,d,col,material=PAINT):
        items.append((x,y,z,w,h,d,*rgb(col),material))
    def panel(x,y,w,h,color,material=PAINT,z=.035,th=.03):
        box(x,y,back-z,w,h,th,color,material)
    def uplight(x,z,col,r=.12):
        box(x,height-.10,z,r,.07,r,graphite)
        box(x,height-.14,z,r*.8,.02,r*.8,col,GLOW)
    def sash(x,y,w,h,cols,rows,frame=graphite):
        panel(x,y,w+.12,h+.12,frame,z=.04,th=.08)
        panel(x,y,w,h,0xDEF3FF,GLASS,.09)
        for k in range(cols+1):panel(x-w/2+w*k/cols,y,.035,h,frame,z=.115)
        for k in range(rows+1):panel(x,y-h/2+h*k/rows,w,.037,frame,z=.12)
        panel(x,y-h/2-.05,w+.22,.07,frame,z=.14,th=.24)
    def art(x,y,w,h,col):
        panel(x,y,w+.08,h+.08,dark,z=.05,th=.075)
        panel(x,y,w,h,0xF5EFE1,z=.092)
        panel(x,y,w*.86,h*.9,col,PRINT,.11)
    def couch(x,z,w,color):
        for dx in [-w*.42,w*.42]:
            for dz in [-.27,.27]:box(x+dx,.09,z+dz,.052,.18,.05,dark)
        box(x,.24,z,w,.22,.71,color,FABRIC)
        for dx in (-.25,.25):
            box(x+w*dx,.39,z-.05,w*.493,.12,.65,color,FABRIC)
            box(x+w*dx,.618,z+.26,w*.49,.42,.18,color,FABRIC)
        for dx in (-.5,.5):box(x+w*dx,.39,z,.14,.53,.74,color,FABRIC)
    def shelves(x,w):
        for dx in (-w/2,w/2):box(x+dx,1.12,back-.28,.045,2.24,.39,oak,WOOD)
        for k in range(6):
            y=.15+k*.406
            box(x,y,back-.28,w,.04,.39,oak,WOOD)
            if k==5:continue
            for j in range(int(rand(3,10))):
                h=rand(.19,.32)
                box(x-w*.43+j*.055,y+.02+h/2,back-.29,.049,h,.23,
                    pick([0xDBCFB6,0x7C4238,0x355D5F,0x202B3C,0xB28C54,0xD6DBD1]))
            box(x+w*.29,y+.12,back-.28,.23,.18,.22,ivory)
    def plant(x,z,size):
        # Tapered clay planter and a whorl of bent lanceolate leaves.
        pot=pick([0xC4896B,0xC6BC9F,0x51585B])
        box(x,.19*size,z,.37*size,.38*size,.37*size,pot,11)
        for k in range(56):
            a=k*2.39996;spread=rand(.14,.58)
            h=rand(.71,1.30)*(1.26-spread)
            box(x,.36*size,z,a,h*size,spread*size,pick([0x506B42,0x688544,0x4A7C53,0x536E36]),12)
    if style=='loft':
        wall=pick([0xAE7051,0x8A5444,0xC58B68]);finish=BRICK
        ceil=0x414347;floor=0x96948C;surface=CEMENT
        for x in (-3.15,0,3.15):
            sash(x,1.92,2.46,2.67,4,4)
            box(x+1.57,height/2,back-.2,.175,height,.28,graphite)
            box(x+1.57,height-.18,0,.19,.33,9,graphite)
        for y in (height-.63,height-.47):panel(0,y,14,.075,0x777674,z=.34,th=.13)
        for x in (-1.6,1.6):
            box(x,height-.35,.45,.02,.7,.02,dark)
            box(x,height-.71,.45,.4,.15,.4,graphite)
            box(x,height-.79,.45,.36,.025,.36,0xFFEAC1,GLOW)
        plant(1.75*side,back-.8,.92)
    elif style=='ballet':
        wall=ivory;floor=0xD9B78F
        for x in np.arange(-5,5.1,1.65):
            sash(x,1.73,1.28,2.48,2,3,0xE0DFD9)
            panel(x,.28,1.2,.36,0xB3ACA3,SLATS,z=.14)
            box(x, .64,back-.47,.04,1.28,.04,0x56514C)
            box(x,.028,back-.47,.32,.05,.22,graphite)
        for y in (.78,1.08):box(0,y,back-.47,13,.056,.065,0xA76936,WOOD)
        for x in (-2,0,2):box(x,height-.05,0,.22,.08,9,0xFFF9E5,GLOW)
    elif style=='oak':
        wall=0xAC835C;finish=SLATS;ceil=0x94734F;floor=0xB28F67
        for k in range(-2,3):
            x=k*1.16
            panel(x,1.36,1.11,2.54,0xF1E3C4,PANEL,z=.07)
            for h in (.18,1.,1.76,2.58):panel(x,h,1.1,.024,0x7C5538,z=.105)
            panel(x,1.37,.018,2.5,0x8B6B44,z=.106)
        box(0,2.75,back-.19,14,.17,.34,0x704932,WOOD)
        box(0,2.64,back-.19,14,.03,.19,0xFFDE9C,GLOW)
        for z in np.arange(-3,back,.94):box(0,height-.07,z,13,.12,.12,0x6C4730)
        plant(1.36*side,back-.78,1.24)
    elif style=='studio':
        wall=0x32353E;ceil=0x21232B;finish=CEMENT;floor=0x535360;surface=WOOD
        for k in range(-5,6):
            x=k*.82
            panel(x,1.47,.76,2.6,0x242632,SLATS,z=.06,th=.09)
            if k%2:panel(x,1.53,.042,2.12,accent,GLOW,z=.119)
        for h in (.11,2.89):panel(0,h,12,.028,accent,GLOW,z=.14)
        for z in np.arange(-3,back,1.2):
            box(0,height-.13,z,12,.22,.16,0x121518)
            box(0,height-.25,z,5,.018,.052,0xE1ECFF,GLOW)
        for x in (-1.72,1.72):
            box(x,.38,back-.52,.46,.76,.44,dark)
            box(x,.42,back-.754,.39,.61,.03,0x2F3036,FABRIC)
    elif style=='living':
        wall=pick([0xAEB8AC,0xC9C1B5,0xCED1CA]);floor=oak
        couch(-side*.65,back-.78,2.21,pick([0xB08662,0x587574,0xA79C86]))
        art(-side*.57,1.73,1.48,1.,0xAA5440)
        shelves(side*1.49,1.11)
        plant(-side*2.15,back-.87,1.12)
        for x in (-1.25,1.25):uplight(x,.62,0xFFE8B4)
    elif style=='gallery':
        wall=ivory;ceil=0xDFE1E1;floor=0xBAB8B6;surface=STONE
        for i in range(-3,4):
            art(i*1.5,1.61,1.06,1.46,pick([0x395861,0xBF5531,0x3E477D,0xAF863B]))
            uplight(i*1.5,back-1.08,0xFFF3DC,.16)
        box(0,height-.05,back-1.08,13,.08,.048,graphite)
        box(side*.8,.43,back-1.02,1.55,.09,.46,oak,WOOD)
        for dx in (-.67,.67):box(side*.8+dx,.195,back-1.02,.068,.39,.42,dark)
    elif style=='gym':
        wall=0xC3D0C8;ceil=0xC5C9CB;floor=0xD5A268
        for x in np.arange(-5,5.1,.74):panel(x,.74,.72,1.44,0x355A76,FABRIC,z=.085,th=.12)
        for x in (-2.4,0,2.4):
            sash(x,2.98,2.15,.85,3,1,0x485C66)
            box(x,height-.18,0,.12,.36,11,ivory)
        for x in (side*1.1,side*1.94):box(x,1.29,back-.28,.08,2.58,.13,oak,WOOD)
        for y in np.arange(.23,2.64,.225):box(side*1.52,y,back-.31,.84,.05,.06,0xDCB482)
        for z in (0.,2.):box(0,height-.25,z,8,.08,.14,0xFFFAEE,GLOW)
    elif style=='lounge':
        wall=0x403D39;finish=SLATS;ceil=0x46413F;floor=0x88786B;surface=STONE
        panel(0,1.5,2.44,2.85,0xA09582,STONE,z=.06,th=.065)
        for x in (-1.27,1.27):
            panel(x,1.51,.045,2.93,0xFFD8A3,GLOW,z=.1)
            box(x,1.05,back-.54,.045,2.1,.045,0x765633)
            box(x,2.08,back-.54,.4,.52,.4,0xFFDCAB,13)
        couch(-side*.56,back-.72,1.38,0x6D5247)
        plant(side*1.8,back-.71,1.07)
    else:raise ValueError(style)
    box(0,-.055,0,24,.11,24,floor,surface)
    box(0,height+.06,0,24,.12,24,ceil)
    box(0,height*.5,back+.06,12,height,.12,wall,finish)
    panel(0,.068,12,.136,0x433D39 if style in ('lounge','studio') else 0x91857A,z=.025)
    for sign in (-1,1):box(sign*4.25,height*.5,back-5,.12,height,10,wall,finish)
    return style,np.asarray(items,'f'),(angle,shift,back,height,light,rand(1,100),side)


class Indoor:
    def __init__(self,g,atlas_size,quad):
        self.g=g
        self.prog=g.program(vertex_shader=(HERE/'room.vert').read_text(),fragment_shader=(HERE/'room.frag').read_text())
        self.bg=g.program(vertex_shader=quad,fragment_shader=(HERE/'composite.frag').read_text())
        self.quad=g.vertex_array(self.bg,[])
        self.tex=g.texture((432,768),4)
        self.tex.repeat_x=self.tex.repeat_y=False
        self.fb=g.framebuffer([self.tex],g.depth_renderbuffer(self.tex.size))
        self.shadow=g.texture((atlas_size[0]//2,atlas_size[1]//2),1)
        self.shadow.repeat_x=self.shadow.repeat_y=False
        self.mask=g.framebuffer([self.shadow])
        self.reflect=g.texture(self.shadow.size,1)
        self.reflect.repeat_x=self.reflect.repeat_y=False
        self.mirror=g.framebuffer([self.reflect])
        self.feet=g.buffer(reserve=240*8*16,dynamic=True)
        self.blocks=g.buffer(reserve=2048*40,dynamic=True)
        self.vao=g.vertex_array(self.prog,[(g.buffer(CUBE.tobytes()),'3f 3f','pos','n'),
                                  (self.blocks,'3f 3f 3f 1f /i','center','size','color','material')])
    def setup(self,c,rig,mat,data,*,stride=1):
        if abs(c['aim']-c['height'])>1e-5:raise ValueError('Indoor requires level cameras')
        extra=c.get('support_shadows')
        centers,self.contact=ground(rig,mat,data,preserve=extra is not None)
        if extra is not None:
            if extra.shape!=(len(mat),4,4) or not np.isfinite(extra).all():
                raise ValueError('Invalid knee/hand shadow points')
            centers=np.concatenate([centers,extra.astype('f')],axis=1)
        self.bg['supportCount'].value=centers.shape[1]
        self.feet.write(np.ascontiguousarray(centers[::stride]));self.feet.bind_to_storage_buffer(2)
        style,boxes,params=scene(c)
        self.style=style
        self.blocks.write(boxes)
        h=c['height'];dist=c['distance']
        focal=1./math.tan(math.radians(c['fov'])/2)
        self.prog['camera'].value=dist,h,focal
        self.prog['room'].value=params[:4]
        self.prog['side'].value=float(params[6])
        self.prog['level'].value=params[4];self.prog['seed'].value=params[5]
        self.prog['style'].value=STYLES.index(style)
        self.fb.use();self.fb.clear(.25,.25,.25,1)
        self.g.enable_only(self.g.DEPTH_TEST)
        self.vao.render(instances=len(boxes))
        self.tex.build_mipmaps()
        axis=math.sin(c['theta']),math.cos(c['theta'])
        self.bg['cam'].value=dist,h,focal*192,dist+params[2]
        self.bg['axis'].value=axis
        self.bg['pivot'].value=(axis[1]*c['offset'],-axis[0]*c['offset'])
        self.bg['shadows'].value=1
        self.bg['reflection'].value=2
        self.bg['gloss'].value=(.065,.16,.085,.20,.10,.135,.17,.14)[STYLES.index(style)]
        self.bg['strength'].value=.22+.055*c['key']

    def draw(self,target,surface,items,*,count=240):
        self.g.enable_only(0)
        self.mask.use();self.mask.clear()
        surface['projectShadow'].value=True
        surface['mirror'].value=False
        for body,alpha,tex,vao in items:
            if alpha:continue
            surface['body'].value=body
            vao.render(instances=count)
        self.mirror.use();self.mirror.clear()
        surface['mirror'].value=True
        for body,alpha,tex,vao in items:
            if alpha:continue
            surface['body'].value=body
            vao.render(instances=count)
        surface['mirror'].value=False
        surface['projectShadow'].value=False
        target.use();target.depth_mask=True;target.clear()
        self.tex.use(0);self.shadow.use(1);self.reflect.use(2)
        self.quad.render(vertices=3)
