import {spawn} from 'node:child_process';
import {once} from 'node:events';
import * as ort from 'onnxruntime-node';

class PacketReader {
  constructor(stream) {
    this.iterator = stream[Symbol.asyncIterator]();
    this.chunks = []; this.size = 0; this.offset = 0;
  }
  async read(length) {
    while (this.size < length) {
      const next = await this.iterator.next();
      if (next.done) throw new Error('TensorRT bridge exited');
      this.chunks.push(next.value); this.size += next.value.length;
    }
    const result = Buffer.allocUnsafe(length);
    let written = 0;
    while (written < length) {
      const chunk = this.chunks[0], count = Math.min(length - written, chunk.length - this.offset);
      chunk.copy(result, written, this.offset, this.offset + count);
      written += count; this.offset += count; this.size -= count;
      if (this.offset === chunk.length) {this.chunks.shift(); this.offset = 0;}
    }
    return result;
  }
  async header() {
    const length = (await this.read(4)).readUInt32LE();
    if (length > 1024 * 1024) throw new Error('TensorRT bridge returned an invalid packet header');
    return JSON.parse((await this.read(length)).toString());
  }
}

export class TrtSession {
  static async create(engine, plugin, script) {
    const child = spawn(process.env.VISUAL_JEV_PYTHON || '/usr/bin/python3', [script, '--engine', engine, '--plugin', plugin], {
      env: {...process.env, LD_LIBRARY_PATH: '/usr/local/cuda/lib64:' + (process.env.LD_LIBRARY_PATH || '')},
      stdio: ['pipe', 'pipe', 'inherit'],
    });
    const reader = new PacketReader(child.stdout);
    try {
      const ready = await reader.header();
      if (!ready.ready) throw new Error('TensorRT bridge did not initialize');
      return new TrtSession(child, reader, ready);
    } catch (error) {child.kill(); throw error;}
  }
  constructor(child, reader, ready) {
    this.child = child; this.reader = reader; this.pendingRelease = [];
    this.inputNames = ready.inputs; this.outputNames = ready.outputs;
  }
  async write(buffer) {
    if (!this.child.stdin.write(buffer)) await once(this.child.stdin, 'drain');
  }
  async run(feeds, fetches, {keepDevice = fetches?.filter(name => name.startsWith('present.')) || []} = {}) {
    const entries = Object.entries(feeds);
    const header = {
      inputs: entries.map(([name, tensor]) => ({name, dtype: tensor.type, dims: tensor.dims,
        bytes: tensor.deviceRef === undefined ? tensor.data.byteLength : 0,
        ...(tensor.deviceRef === undefined ? {} : {reference: tensor.deviceRef})})),
      fetches, keep_device: keepDevice, release: this.pendingRelease.splice(0),
    };
    const text = Buffer.from(JSON.stringify(header)), size = Buffer.alloc(4);
    size.writeUInt32LE(text.length);
    await this.write(size); await this.write(text);
    for (const [, tensor] of entries) if (tensor.deviceRef === undefined)
      await this.write(Buffer.from(tensor.data.buffer, tensor.data.byteOffset, tensor.data.byteLength));
    const response = await this.reader.header(), outputs = {};
    this.lastRun = {gpuMs: response.gpu_ms, graphReplay: response.cuda_graph_replay};
    const constructors = {float32: Float32Array, float16: Uint16Array, int32: Int32Array, int64: BigInt64Array};
    for (const item of response.outputs) {
      if (item.reference !== undefined) {
        let disposed = false;
        outputs[item.name] = {type: item.dtype, dims: item.dims, deviceRef: item.reference, dispose: () => {
          if (!disposed) this.pendingRelease.push(item.reference);
          disposed = true;
        }};
      } else {
        const buffer = await this.reader.read(item.bytes), Ctor = constructors[item.dtype];
        if (!Ctor) throw new Error('Unsupported TensorRT result type ' + item.dtype);
        const aligned = buffer.buffer.slice(buffer.byteOffset, buffer.byteOffset + buffer.byteLength);
        outputs[item.name] = new ort.Tensor(item.dtype, new Ctor(aligned), item.dims);
      }
    }
    return outputs;
  }
  async release() {
    if (this.child.exitCode !== null || this.child.signalCode !== null) return;
    const exited = once(this.child, 'exit');
    this.child.stdin.end();
    await exited;
  }
}
