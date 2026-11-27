// Render only terrain observed by Harvy. Grid layout is X, Z, Y (11 × 11 × 7).
function drawWorld(canvas, live, terrain) {
  if (!live.voxels) return;
  const width=terrain?.width || 11, height=terrain?.height || 7;
  if (terrain) live={...live, voxels:terrain.voxels, names:terrain.names, self:terrain.position};
  const bytes = Uint8Array.from(atob(live.voxels), c => c.charCodeAt(0));
  if (bytes.length !== 2*width*width*height) return;
  const states = new DataView(bytes.buffer);
  const ctx = canvas.getContext('2d'), w = canvas.width, h = canvas.height;
  const frame = ctx.createImageData(w, h), position = live.self.position;
  const origin = position.map((p, i) => p - Math.floor(p) + [width>>1, (height>>1)+1.62, width>>1][i]);
  const yaw = live.self.yaw * Math.PI / 180, pitch = live.self.pitch * Math.PI / 180;
  const sy = Math.sin(yaw), cy = Math.cos(yaw), sp = Math.sin(pitch), cp = Math.cos(pitch);
  const colors = {};
  for (const [id, name] of Object.entries(live.names)) {
    if (/^(air|cave_air|void_air)$/.test(name)) continue;
    colors[id] = /leaves|moss|grass|fern/.test(name) ? [97,140,65] :
      /water/.test(name) ? [57,105,170] : /sand|birch|end_stone/.test(name) ? [195,184,145] :
      /log|wood|dirt|plank/.test(name) ? [126,91,59] : /lava/.test(name) ? [241,119,31] :
      /snow|ice/.test(name) ? [210,224,231] : [121,121,118];
  }
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
    const u = (2*x/w-1)*.94, v = (1-2*y/h)*.94*h/w;
    const ray = [-sy*(cp-v*sp)+u*cy, sp+v*cp, -cy*(cp-v*sp)-u*sy];
    const pos = origin.map(Math.floor), delta = ray.map(d => 1/Math.max(1e-9,Math.abs(d)));
    const side = ray.map((d,i) => delta[i]*(d<0 ? origin[i]-pos[i] : pos[i]+1-origin[i]));
    let rgb = ray[1] >= 0 ? [136,177,212] : [104,119,121], shade = 1;
    for (let n=0;n<width*3;n++) {
      const a = side[0]<side[1] ? (side[0]<side[2]?0:2) : (side[1]<side[2]?1:2);
      const dist = side[a]; side[a] += delta[a]; pos[a] += Math.sign(ray[a]);
      const [bx,by,bz] = pos;
      if (bx<0||bz<0||by<0||bx>=width||bz>=width||by>=height) break;
      const color = colors[states.getUint16(2*((bx*width+bz)*height+by),true)];
      if (color) {
        rgb=color;
        const i=(a+1)%3,j=(a+2)%3;
        const tx=Math.floor((origin[i]+dist*ray[i])*16), ty=Math.floor((origin[j]+dist*ray[j])*16);
        shade=[.82,1,.68][a]*(.92+.02*((tx*13^ty*29)&7));
        break;
      }
    }
    const k=4*(y*w+x);
    for (let j=0;j<3;j++) frame.data[k+j]=rgb[j]*shade;
    frame.data[k+3]=255;
  }
  ctx.putImageData(frame,0,0);
  ctx.fillStyle='#eee'; ctx.fillRect(w/2-3,h/2,7,1);ctx.fillRect(w/2,h/2-3,1,7);
}
