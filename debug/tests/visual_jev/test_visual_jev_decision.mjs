import assert from 'node:assert/strict';
import fs from 'node:fs/promises';
import path from 'node:path';
import jpeg from '../../perception/visual_jev/node_modules/jpeg-js/index.js';
import {loadDecisionModel} from '../../perception/visual_jev/model.mjs';
import {normalizeQuestions} from '../../perception/visual_jev/server.mjs';

const root=process.cwd(), output=path.join(root,'debug/visual_jev');
const request=JSON.parse(await fs.readFile(path.join(root,'perception/visual_jev/example_request.json'),'utf8'));
const frame=jpeg.decode(await fs.readFile(path.join(output,'front_camera.jpg')),{useTArray:true,formatAsRGBA:true});
const image={rgb:frame.data,width:frame.width,height:frame.height,channels:4};
const questions=normalizeQuestions(request.questions);
questions.push(
  {name:'monitor',instruction:'Is a computer monitor visible in the image?',options:['yes','no']},
  {name:'setting',instruction:'Choose the setting that best describes the entire image. Consider the visible furniture and objects.',options:['indoor workspace','outdoor road','forest','kitchen','bedroom']},
);
const config={modelDir:path.join(root,'perception/models/visual_jev_4b_onnx'),
  threads:Number(process.env.VISUAL_JEV_THREADS||4),onStatus:message=>console.error(message)};
const original=await loadDecisionModel({...config,batchSize:1});
let baseline;
try {baseline=await original.model.decide({image,questions,context:request.state});}
finally {await original.runner.dispose();}
const loaded=await loadDecisionModel({...config,batchSize:4});
const {runner,model}=loaded;
try {
  const encoded=await runner.encode(image,request.state), prefix=await runner.prefill(encoded);
  const results=[];
  let sequential;
  try {
    for (const batchSize of [1,4,4,1,4,1]) {
      const start=performance.now(),answers=[];
      for(let i=0;i<questions.length;i+=batchSize)
        answers.push(...await runner.branch(questions.slice(i,i+batchSize),encoded,prefix));
      let maxLogitError=0,maxProbabilityError=0,batchLogitError=0,batchProbabilityError=0;
      for(let q=0;q<questions.length;q++) {
        assert.equal(answers[q].choice,baseline.answers[q].choice);
        for(let i=0;i<answers[q].logits.length;i++) {
          maxLogitError=Math.max(maxLogitError,Math.abs(answers[q].logits[i]-baseline.answers[q].logits[i]));
          maxProbabilityError=Math.max(maxProbabilityError,Math.abs(answers[q].probabilities[i]-baseline.answers[q].probabilities[i]));
          if(sequential) {
            batchLogitError=Math.max(batchLogitError,Math.abs(answers[q].logits[i]-sequential[q].logits[i]));
            batchProbabilityError=Math.max(batchProbabilityError,Math.abs(answers[q].probabilities[i]-sequential[q].probabilities[i]));
          }
        }
      }
      if(!sequential)sequential=answers;
      const result={batch_size:batchSize,branch_ms:performance.now()-start,max_logit_error:maxLogitError,max_probability_error:maxProbabilityError,
        batch_logit_error:batchLogitError,batch_probability_error:batchProbabilityError};
      console.error(JSON.stringify(result));results.push(result);
    }
  } finally {for(const tensor of Object.values(prefix))tensor.dispose?.();}
  const result={device:'workstation-cpu',threads:Number(process.env.VISUAL_JEV_THREADS||4),questions:questions.length,baseline,results};
  await fs.writeFile(path.join(output,`batch_benchmark_threads${config.threads}.json`),JSON.stringify(result,null,2));
  for(const r of results) {
    // INT4 accuracy_level=4 selects different approximate GEMM kernels when M
    // changes. Check both answer identity and probability drift against singles.
    assert.ok(r.max_logit_error<0.2,`original INT4 logit error: ${r.max_logit_error}`);
    assert.ok(r.max_probability_error<0.001,`original probability error: ${r.max_probability_error}`);
    assert.ok(r.batch_logit_error<0.2,`batch INT4 logit error: ${r.batch_logit_error}`);
    assert.ok(r.batch_probability_error<0.001,`batch probability error: ${r.batch_probability_error}`);
  }
  console.log(JSON.stringify({passed:results.length,results},null,2));
} finally {await runner.dispose();}
