const fs=require('fs'),read=p=>fs.readFileSync(p,'utf8')
let js=require('esbuild').buildSync({entryPoints:['fullmulti.js'],bundle:true,minify:true,write:false}).outputFiles[0].text
fs.writeFileSync('fullmulti.html',('<!doctype html><!--'+read('rocket/LICENSE.md')+'-->'+read('template.html').slice(15)).replace('__MOVES__',()=>read('moves.txt')).replace('__JS__',()=>js).replace('__MODEL__',()=>JSON.stringify(Object.fromEntries(['01','07','08'].map(k=>[k,fs.readFileSync('rocket/'+k+'.glb').toString('base64')])))).replace('__CLIPS__',()=>read('multiclips.txt')))
