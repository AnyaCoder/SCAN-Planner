import {
  mropePositions, nextPosition, prefixText, prepareImage, rgbaToRgb, suffixText,
} from '@s1s2/web/media';

// One GPU graph includes vision, all independent questions and option readout.
export class FullGraphRunner {
  constructor(model, session, grid, fallback, status) {
    this.model = model; this.session = session; this.grid = grid;
    this.fallback = fallback; this.status = status;
  }

  async decide({image, questions, context = ''}) {
    const start = performance.now(), m = this.model, spec = m.spec, H = spec.text.model.hidden;
    const rgb = image.channels === 4 ? rgbaToRgb(image.rgb) : image.rgb;
    const prep = prepareImage(rgb, image.height, image.width, spec.preprocess);
    const preprocessMs = performance.now() - start;
    if (prep.grid.some((value, i) => value !== this.grid[i])) {
      this.status.backend = 'onnxruntime-cpu-int4-text/onnxruntime-cpu-int4-vision';
      return this.fallback.decide({image, questions, context});
    }
    this.status.backend = 'tensorrt-w4a16-full-graph';
    const prefix = m.tok.encode(prefixText(context, prep.mergedTokens));
    const imagePositions = prefix.map(id => id === spec.prompt.imagePad);
    const imageIndices = prefix.flatMap((_, i) => imagePositions[i] ? [0, i] : []);
    if (imageIndices.length !== 2 * prep.mergedTokens) throw new Error('Image token count mismatch');
    const suffixes = questions.map(q => m.tok.encode(suffixText(q.instruction, q.options)));
    const ids = [...prefix, ...suffixes.flat()], L = ids.length, T = m.ort.Tensor;
    const textEmbeds = await m.embed(ids.filter((_, i) => i >= prefix.length || !imagePositions[i]));
    const embeds = new Float32Array(L * H);
    for (let i = 0, row = 0; i < L; ++i) if (i >= prefix.length || !imagePositions[i]) {
      embeds.set(textEmbeds.subarray(row * H, (row + 1) * H), i * H); ++row;
    }
    const prefixPositions = mropePositions(imagePositions, prep.grid, spec.preprocess.mergeSize);
    const base = nextPosition(prefixPositions), positions = new BigInt64Array(3 * L);
    for (let axis = 0; axis < 3; ++axis) {
      positions.set(BigInt64Array.from(prefixPositions[axis], BigInt), axis * L);
      let offset = prefix.length;
      for (const suffix of suffixes) {
        for (let i = 0; i < suffix.length; ++i) positions[axis * L + offset + i] = BigInt(base + i);
        offset += suffix.length;
      }
    }
    const branches = new Int32Array(L).fill(-1), readout = new Int32Array(2 * questions.length);
    const optionMask = new Float32Array(questions.length * 16).fill(-10000);
    let offset = prefix.length;
    for (let q = 0; q < questions.length; ++q) {
      branches.fill(q, offset, offset + suffixes[q].length); offset += suffixes[q].length;
      readout[2 * q + 1] = offset - 1;
      optionMask.fill(0, q * 16, q * 16 + questions[q].options.length);
    }
    const feeds = {
      pixel_values: m.tensor(prep.pixelValues, [prep.rows, prep.dim]),
      inputs_embeds: m.tensor(embeds, [1, L, H]),
      position_ids: new T('int64', positions, [3, 1, L]),
      attention_mask: new T('int64', new BigInt64Array(L).fill(1n), [1, L]),
      branch_ids: new T('int32', branches, [1, L]),
      image_indices: new T('int32', Int32Array.from(imageIndices), [prep.mergedTokens, 2]),
      readout_indices: new T('int32', readout, [questions.length, 2]),
      option_mask: new T('float32', optionMask, [questions.length, 16]),
    };
    const prepareMs = performance.now() - start, gpuStart = performance.now();
    const outputs = await this.session.run(feeds, ['probabilities', 'answer_logits']);
    try {
      const probs = await m.toF32(outputs.probabilities), logits = await m.toF32(outputs.answer_logits);
      const answers = questions.map((question, q) => {
        const probabilities = Array.from(probs.subarray(q * 16, q * 16 + question.options.length));
        const values = Array.from(logits.subarray(q * 16, q * 16 + question.options.length));
        const ranked = probabilities.map((probability, choice) => ({probability, choice})).sort((a, b) => b.probability - a.probability);
        const sortedLogits = [...values].sort((a, b) => b - a);
        const choice = ranked[0].choice;
        return {name: question.name, modality: 'image', task: 'choice', available: true, path: 's1',
          decision: question.options[choice], choice, probability: probabilities[choice], probabilities,
          logits: values, margin: ranked[0].probability - ranked[1].probability,
          rawMargin: sortedLogits[0] - sortedLogits[1], options: question.options};
      });
      return {answers, cost: {ms: performance.now() - start,
        parts: {preprocess: preprocessMs, text_prepare: prepareMs - preprocessMs, full_graph: performance.now() - gpuStart},
        gpu_ms: this.session.lastRun.gpuMs, cuda_graph_replay: this.session.lastRun.graphReplay,
        passes: 1, question_batch_size: questions.length,
        imageTokens: prep.mergedTokens, grid: prep.grid, resized: prep.resized}};
    } finally {for (const tensor of Object.values(outputs)) tensor.dispose?.();}
  }

  async dispose() {await this.session.release(); await this.model.dispose();}
}
