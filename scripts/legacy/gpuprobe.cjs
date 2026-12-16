const {chromium}=require('playwright')
;(async()=>{for(const args of [['--enable-unsafe-swiftshader'],['--enable-gpu','--use-angle=d3d11','--ignore-gpu-blocklist','--force-high-performance-gpu']]){
let b=await chromium.launch({executablePath:process.env.LOCALAPPDATA+'/ms-playwright/chromium_headless_shell-1228/chrome-headless-shell-win64/chrome-headless-shell.exe',args})
try{let p=await b.newPage()
console.log(args,await p.evaluate(()=>{let gl=document.createElement('canvas').getContext('webgl2');return gl&&gl.getParameter(gl.getExtension('WEBGL_debug_renderer_info').UNMASKED_RENDERER_WEBGL)}))
}finally{await b.close()}
}})()
