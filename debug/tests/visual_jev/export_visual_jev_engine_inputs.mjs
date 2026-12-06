import fs from 'node:fs/promises';
import path from 'node:path';
import jpeg from '../../perception/visual_jev/node_modules/jpeg-js/index.js';
import {prefixText,suffixText} from '../../perception/visual_jev/node_modules/@s1s2/web/dist/media.js';
import {loadDecisionModel} from '../../perception/visual_jev/model.mjs';

const root=process.cwd(), fixture=path.join(root,'debug/visual_jev/front_camera.jpg');
const output=path.join(root,'debug/visual_jev/full_engine_inputs.bin');
const request=JSON.parse(await fs.readFile(path.join(root,'perception/visual_jev/example_request.json'),'utf8'));
const frame=jpeg.decode(await fs.readFile(fixture),{useTArray:true,formatAsRGBA:true});
const loaded=await loadDecisionModel({modelDir:path.join(root,'perception/models/visual_jev_4b_onnx'),batchSize:1});
const runner=loaded.runner,model=loaded.model;
try {
  const image={rgb:frame.data,width:frame.width,height:frame.height,channels:4};
  const encoded=await runner.encode(image,request.state);
  const records=[],chunks=[];
  const add=(name,type,dims,array)=>{
    const bytes=Buffer.from(array.buffer,array.byteOffset,array.byteLength);
    records.push({name,type,dims,bytes:bytes.length});chunks.push(bytes);
  };
  add('pixel_values','float32',[encoded.prep.rows,encoded.prep.dim],encoded.prep.pixelValues);
  const prefixIds=model.tok.encode(prefixText(request.state,encoded.prep.mergedTokens));
  const imageIndices=prefixIds.flatMap((id,index)=>id===model.spec.prompt.imagePad?[index]:[]);
  add('image_token_indices','int32',[imageIndices.length],Int32Array.from(imageIndices));
  add('inputs_embeds','float32',[1,encoded.length,model.spec.text.model.hidden],encoded.embeds);
  add('position_ids','int64',[3,1,encoded.length],BigInt64Array.from(
    encoded.positions.flatMap(values=>Array.from(values)),BigInt));
  for(let i=0;i<3;i++)add(`deepstack_${i}`,'float32',[1,encoded.length,model.spec.text.model.hidden],encoded.stacks[i]);
  const base=encoded.positions.flatMap(values=>Array.from(values)).reduce((m,x)=>Math.max(m,Number(x)),-1)+1;
  for(let qi=0;qi<2;qi++) {
    const q=runner.model.tok;
    const item=Object.values(request.questions)[qi];
    const question={instruction:item.instructions,options:Object.entries(item.criteria).map(([id,desc])=>desc?`${id}: ${desc}`:id)};
    const ids=q.encode(suffixText(question.instruction,question.options));
    const embeds=await model.embed(ids);
    add(`branch_${qi}_embeds`,'float32',[1,ids.length,model.spec.text.model.hidden],embeds);
    add(`branch_${qi}_position_ids`,'int64',[3,1,ids.length],BigInt64Array.from(
      Array.from({length:3*ids.length},(_,i)=>BigInt(base+i%ids.length))));
    records.push({name:`branch_${qi}`,ids:ids.length,options:question.options});
  }
  const header={format:'visual-jev-inputs-v1',length:encoded.length,hidden:model.spec.text.model.hidden,
    imageTokens:encoded.prep.mergedTokens,grid:encoded.prep.grid,resized:encoded.prep.resized,
    records,created:new Date().toISOString()};
  const json=Buffer.from(JSON.stringify(header));
  await fs.writeFile(output,Buffer.concat([Buffer.from([json.length&255,(json.length>>>8)&255,(json.length>>>16)&255,(json.length>>>24)&255]),json,...chunks]));
  console.log(JSON.stringify({output,length:encoded.length,grid:encoded.prep.grid,branches:records.filter(x=>x.name.startsWith('branch_'))}));
} finally {await runner.dispose();}
