import assert from 'node:assert/strict';
import fs from 'node:fs/promises';
import path from 'node:path';
import * as ort from '../../../perception/visual_jev/node_modules/onnxruntime-node/dist/index.js';
import {TrtSession} from '../../../perception/visual_jev/trt_session.mjs';

const root=process.cwd();
const fixture=JSON.parse(await fs.readFile(path.join(root,'debug/visual_jev/bridge_reference.json'),'utf8'));
const session=await TrtSession.create(
  path.join(root,'debug/visual_jev/int4_plugin_float.engine'),
  path.join(root,'perception/visual_jev/runtime/trt-build/libvisual_jev_trt.so'),
  path.join(root,'perception/visual_jev/trt/bridge.py'));
const results=[];
try {
  for(const sample of fixture) {
    const outputs=await session.run({A:new ort.Tensor('float32',Float32Array.from(sample.activation),[sample.rows,64])},['Y']);
    assert.deepEqual(outputs.Y.dims,[sample.rows,64]);
    let maxError=0;
    for(let i=0;i<sample.reference.length;i++)maxError=Math.max(maxError,Math.abs(outputs.Y.data[i]-sample.reference[i]));
    assert.ok(maxError<0.008,`bridge maximum error: ${maxError}`);
    const cached=await session.run({A:new ort.Tensor('float32',Float32Array.from(sample.activation),[sample.rows,64])},['Y'],{keepDevice:['Y']});
    assert.equal(typeof cached.Y.deviceRef,'string');
    const chained=await session.run({A:cached.Y},['Y'],{keepDevice:[]});
    let residentError=0;
    for(let i=0;i<sample.chained.length;i++)residentError=Math.max(residentError,Math.abs(chained.Y.data[i]-sample.chained[i]));
    assert.ok(residentError<0.03,`resident tensor error: ${residentError}`);
    cached.Y.dispose();
    chained.Y.dispose();outputs.Y.dispose();
    results.push({rows:sample.rows,max_absolute_error:maxError,resident_max_error:residentError});
  }
} finally {await session.release();}
console.log(JSON.stringify({passed:results.length,results},null,2));
