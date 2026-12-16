// Only explicit triangle ownership can cause a geometric selection.
// Free-text search and station proximity are catalogue operations.
export const structureKey = row=>"building:"+row.id;
export const retired = row=>row.registry?.status===1007;

const german=word=>word.replaceAll("ä","ae").replaceAll("ü","ue").replaceAll("ö","oe").replaceAll("ß","ss");
const compact=word=>word.normalize("NFD").replace(/\p{Mark}/gu,"").replaceAll("ß","ss").replace(/[\s._/-]+/gu,"");
const tokens=value=>{
  const word=String(value).toLocaleLowerCase("de-CH");
  return [...new Set([compact(word), compact(german(word))])];
};
const types=new Map([
  [1110,"独户住宅"],[1121,"双户住宅"],[1122,"多户住宅"],[1130,"集体住宅"],
  [1211,"酒店"],[1220,"办公楼"],[1230,"商业建筑"],[1231,"餐厅"],
  [1242,"车库"],[1251,"工业建筑"],[1252,"仓储设施"],[1261,"文化及休闲建筑"],
  [1263,"教育及研究建筑"],[1264,"医疗机构"],[1265,"体育设施"],
]);
export const buildingUse=row=>types.get(row.registry?.use)||row.registry?.kind||"用途未登记";
export const buildingName=row=>row.addresses[0]||buildingUse(row)+" · "+row.egid;

export function structureBook(doc) {
  const list=doc.structures?.items??[];
  const map=new Map(list.map(item=>[item.id,item]));
  const views=new Map();
  for(const item of doc.elevations?.items??[]){
    if(!views.has(item.gid))views.set(item.gid,[]);
    views.get(item.gid).push(item);
  }
  const keys=list.map(r=>[r,...[...r.addresses,r.egid,r.id,buildingUse(r),r.registry?.kind]
    .filter(Boolean).flatMap(tokens)]);
  function search(query="",filter="all"){
    const q=tokens(query);
    const rows=[];
    for(const [row,...names] of keys){
      if(filter==="retired"&&!retired(row) || filter==="views"&&!views.has(row.id))continue;
      if(q.some(part=>names.some(name=>name.includes(part))))rows.push(row);
    }
    return rows;
  }
  function nearby(station,filter="all"){
    return search("",filter).reduce((prior,row)=>!prior||Math.abs(row.survey_m-station)<
      Math.abs(prior.survey_m-station)?row:prior,null);
  }
  return {list,search,nearby,views,byID:id=>map.get(id)};
}

export function taggedFaces(record,count){
  const spans=record?.extras?.building_spans??[];
  if(!Array.isArray(spans))throw Error("建筑面索引无效。");
  let last=0;
  for(const span of spans){
    if(!Array.isArray(span)||span.length!==3||!span.slice(0,2).every(Number.isSafeInteger)
       ||span[0]<last||span[1]<=span[0]||span[1]>count||typeof span[2]!=="string"
       ||!/^[A-Za-z0-9_-]{1,96}$/.test(span[2]))throw Error("建筑面范围与模型不符。");
    last=span[1];
  }
  return spans;
}
export function identify(spans,triangle){
  return spans?.find(([start,end])=>start<=triangle&&triangle<end)?.[2]??null;
}
export function selectedView(doc,key){
  const row=doc.structures?.items.find(item=>structureKey(item)===key);
  return row?{name:buildingName(row),pose:row.framing.pose,station:row.survey_m,structure:row.id}:null;
}
