const http=require('node:http'),path=require('node:path'),fs=require('node:fs');
const root=path.resolve(path.dirname(process.argv[1]),'../../outputs/motion_bridge');
http.createServer((r,s)=>{
 const url=r.url.slice(1);
 if(!/^(review\.html|review_data\.js|assets\/videos\/(first|second|wide|occlusion)-30fps\.mp4)$/.test(url))return s.writeHead(204).end();
 const file=path.join(root,url),size=fs.statSync(file).size;
 const m=r.headers.range?.match(/^bytes=(\d+)-(\d*)$/);
 let start=0,end=size-1;
 if(m){start=+m[1];if(m[2])end=+m[2];s.setHeader('Content-Range','bytes '+start+'-'+end+'/'+size)}
 s.writeHead(m?206:200,{'Content-Type':url.endsWith('html')?'text/html; charset=utf-8':url.endsWith('js')?'application/javascript; charset=utf-8':'video/mp4','Accept-Ranges':'bytes','Content-Length':end-start+1});
 const f=fs.createReadStream(file,{start,end});s.on('close',()=>f.destroy());f.pipe(s);
}).listen(17841,'127.0.0.1',()=>console.log(process.pid))
