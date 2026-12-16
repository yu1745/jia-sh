const esbuild=require('esbuild'),fs=require('fs'),cp=require('child_process');
cp.execFileSync(process.execPath,['node_modules/@tailwindcss/cli/dist/index.mjs','-i','style.css','-o','assets/style.css','--minify']);
esbuild.buildSync({entryPoints:['app.jsx'],bundle:true,jsx:'automatic',minify:true,outfile:'assets/app.js',define:{'process.env.NODE_ENV':'"production"'}});
const js=fs.readFileSync('assets/app.js','utf8').replace(/<\/script/ig,'<\\/script');
const extra=fs.existsSync('assets/c40/catalog.js')?'<script src="./assets/c40/catalog.js"></script>':'';
fs.writeFileSync('index.html',`<!doctype html><html lang="zh-CN"><head><meta charset="UTF-8"><meta name="viewport" content="width=device-width, initial-scale=1"><meta name="color-scheme" content="dark"><title>动作回放 · 舞蹈实验室</title><style>${fs.readFileSync('assets/style.css','utf8')}</style></head><body><div id="root"></div><script src="./assets/catalog.js"></script>${extra}<script>${js}</script></body></html>`);
if(extra)fs.writeFileSync('c40.html',fs.readFileSync('index.html','utf8').replace('<html lang=', '<html data-model="c40" lang='));
if(extra&&fs.readFileSync('assets/c40/catalog.js','utf8').includes('纯动作 L'))fs.writeFileSync('scale.html',fs.readFileSync('index.html','utf8').replace('<html lang=', '<html data-model="scale" lang='));
if(extra&&fs.readFileSync('assets/c40/catalog.js','utf8').includes('室内纯动作'))fs.writeFileSync('indoor.html',fs.readFileSync('index.html','utf8').replace('<html lang=', '<html data-model="indoor" lang='));
