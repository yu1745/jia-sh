const fs=require('fs'),read=p=>fs.readFileSync(p,'utf8')
let js=require('esbuild').buildSync({entryPoints:['measure.js'],bundle:true,minify:true,write:false}).outputFiles[0].text
fs.writeFileSync('measure.html',read('template.html').replace('__MOVES__',()=>read('moves.txt')).replace('__JS__',()=>js).replace('__MODEL__',()=>read('model.txt')).replace('__CLIPS__',()=>read('clips.txt')))
