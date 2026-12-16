// A section holds two little-endian heights for each hub XY. NaN denotes
// absent support. Never interpolate a residual across a missing observation.
export const wheelNames=["左前","右前","左后","右后"];

export function hubFrame(track,audit,bytes,index){
  if(!Number.isInteger(index)||index<0||index>=track.rows||
     bytes.byteLength!==32*track.rows||track.rows!==audit.rows)throw Error("轮心与轨迹的记录数不一致。");
  const data=new DataView(bytes,32*index,32);
  const seconds=track.index("seconds")[index],pose=track.at(seconds);
  const wheels=audit.order.map((key,i)=>{
    const prefix="w"+i;
    const hub=["x","y","z"].map(c=>pose[prefix+c]);
    if(!hub.every(Number.isFinite))throw Error("记录中缺少轮心坐标。");
    const base=hub[2]-audit.radius_m;
    const level=offset=>{
      const z=data.getFloat32(8*i+offset,true);
      if(Number.isNaN(z))return {surface_z_m:null,signed_m:null};
      if(!Number.isFinite(z))throw Error("路面高程不可用。");
      return {surface_z_m:z,signed_m:base-z};
    };
    return {key,hub_m:hub,nominal_bottom_m:base,asphalt:level(0),support:level(4)};
  });
  return {control_index:index,seconds,station_m:pose.station,wheels};
}
export function signedMillimetres(value){
  if(!Number.isFinite(value))return "缺测";
  const rounded=Number((1000*value).toFixed(1));
  return (rounded>0?"+":"")+rounded.toFixed(1)+" mm";
}
export function hubLink(params,rows){
  const parse=key=>/^\d+$/.test(params.get(key))?Number(params.get(key)):-1;
  const index=parse("sample"),wheel=parse("hub");
  return wheel>=0&&wheel<4&&index>=0&&index<rows?{index,wheel}:null;
}
