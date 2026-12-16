// Minimal in-memory reader for roadworld.district-geometry.v1. In contrast to
// a general importer this profile has exactly one mesh and zero URI lookups.
// The sole root rotation is the interchange transform to Y-up. In the metric
// Z-up simulation, vertex buffers and pose tracks are already in one frame.
import { taggedFaces } from "./structure-model.mjs";
const fail = () => { throw Error("街区几何格式不匹配。"); };
const types=new Map([[5126,Float32Array],[5121,Uint8Array],[5123,Uint16Array],[5125,Uint32Array]]);
const little=new Uint8Array(new Uint16Array([1]).buffer)[0]===1;
function item(list,i) {
  if(!Array.isArray(list) || !Number.isSafeInteger(i) || i<0 || i>=list.length)fail();
  return list[i];
}
export function glb(bytes, descriptor) {
  const h=new DataView(bytes);
  if(bytes.byteLength<28 || h.getUint32(0,true)!==0x46546c67 ||
     h.getUint32(4,true)!==2 || h.getUint32(8,true)!==bytes.byteLength ||
     h.getUint32(16,true)!==0x4e4f534a)fail();
  const n=h.getUint32(12,true), offset=28+n;
  if(n%4 || n>8*1024*1024 || offset>bytes.byteLength ||
     h.getUint32(n+24,true)!==0x004e4942 || h.getUint32(n+20,true)!==bytes.byteLength-offset)fail();
  const doc=JSON.parse(new TextDecoder("utf-8",{fatal:true}).decode(new Uint8Array(bytes,20,n)));
  const node=doc.nodes?.[0];
  if(doc.asset?.version!=="2.0" || doc.buffers?.length!==1 || "uri" in doc.buffers[0] ||
     doc.buffers[0].byteLength!==bytes.byteLength-offset || doc.meshes?.length!==1 ||
     doc.scene!==0 || doc.scenes?.length!==1 || doc.scenes[0].extras?.roadworld?.schema!=="roadworld.district-geometry.v1" ||
     doc.scenes[0].nodes?.length!==1 || doc.scenes[0].nodes[0]!==0 || doc.nodes?.length!==1 ||
     node.mesh!==0 || node.rotation?.length!==4 ||
     !node.rotation.every((x,i)=>x===[-Math.SQRT1_2,0,0,Math.SQRT1_2][i]) ||
     Object.keys(node).some(k=>!["name","mesh","rotation"].includes(k)))fail();
  function view(id) {
    const b=item(doc.bufferViews,id);
    const at=b.byteOffset??0, size=b.byteLength;
    if(b.buffer!==0 || "byteStride" in b || !Number.isSafeInteger(at) || !Number.isSafeInteger(size) ||
       size<=0 || at<0 || at%4 || offset+at+size>bytes.byteLength)fail();
    return [at+offset,size];
  }
  function attr(id,width,expected=[5126],count) {
    const a=item(doc.accessors,id);
    const T=types.get(a.componentType);
    if(!T || !expected.includes(a.componentType) || (a.byteOffset??0)!==0 || "sparse" in a ||
       (a.normalized??false)!==(a.componentType===5121) || (count!==undefined && a.count!==count) ||
       a.type!==(width===1?"SCALAR":"VEC"+width))fail();
    const [at,size]=view(a.bufferView);
    if(!Number.isSafeInteger(a.count) || size!==a.count*width*T.BYTES_PER_ELEMENT)fail();
    const vector=new T(bytes,at,width*a.count);
    if(!little && T.BYTES_PER_ELEMENT!==1)fail();
    if (T===Float32Array)for(let i=0;i<vector.length;i++)if(!Number.isFinite(vector[i]))fail();
    return vector;
  }
  const images=new Map();
  let faces=0, vertices=0;
  const parts=doc.meshes[0].primitives.map(record=>{
    if((record.mode??4)!==4)fail();
    const mat=item(doc.materials,record.material), a=record.attributes;
    const position=attr(a.POSITION,3), count=position.length/3;
    const index=attr(record.indices,1,[5123,5125]);
    if (index.length%3)fail();
    for(let i=0;i<index.length;i++) if(index[i]>=count)fail();
    faces+=index.length/3;
    vertices+=count;
    const normal="NORMAL" in a?attr(a.NORMAL,3,[5126],count):null;
    const tint="COLOR_0" in a?attr(a.COLOR_0,4,[5121],count):null;
    const uv="TEXCOORD_0" in a?attr(a.TEXCOORD_0,2,[5126],count):null;
    const ref=mat.pbrMetallicRoughness.baseColorTexture?.index;
    let image;
    if(ref!==undefined) {
      image=item(doc.textures,ref).source;
      const data=item(doc.images,image);
      if("uri" in data || !uv || !["image/png","image/jpeg"].includes(data.mimeType))fail();
      if(!images.has(image)) {
        const [start,size]=view(data.bufferView);
        images.set(image,new Blob([new Uint8Array(bytes,start,size)],{type:data.mimeType}));
      }
    }
    const spans=taggedFaces(record,index.length/3);
    return {mat,position,index,normal,tint,uv,image,spans};
  });
  if(!parts.length || faces!==descriptor.faces || vertices!==descriptor.vertices)fail();
  return {parts,images};
}
