import path from "node:path";
import { Worker } from "node:worker_threads";

import { TrainingWindow } from "../../application/data/Windows";
import { BatchEngine } from "../../application/ports/BatchEngine";
import { SeededWindow } from "../../application/training/BatchComputation";
import { TinyGPT } from "../../domain/model/TinyGPT";
import { addGradients, flattenValues } from "../../domain/nn/ParameterVector";
import { WorkerInit, WorkerRequest, WorkerResponse } from "./messages";

export class WorkerBatchEngine implements BatchEngine {
  private readonly workers: Worker[];

  constructor(
    private readonly model: TinyGPT,
    readonly workerCount: number,
  ) {
    const init: WorkerInit = { config: model.config };
    this.workers = Array.from({ length: workerCount }, () => spawnWorker(init));
  }

  async computeGradients(batch: readonly SeededWindow[]): Promise<number> {
    const parameters = this.model.parameters();
    const values = flattenValues(parameters);
    const responses = await this.dispatch(batch, (windows) => ({
      kind: "gradients",
      parameters: values,
      windows,
      batchSize: batch.length,
    }));

    this.model.zeroGrad();
    let lossSum = 0;
    for (const response of responses) {
      if (response.gradients) addGradients(parameters, response.gradients);
      lossSum += response.lossSum;
    }
    return lossSum / batch.length;
  }

  async measureLoss(windows: readonly TrainingWindow[]): Promise<number> {
    const values = flattenValues(this.model.parameters());
    const responses = await this.dispatch(windows, (share) => ({ kind: "loss", parameters: values, windows: share }));
    const lossSum = responses.reduce((sum, response) => sum + response.lossSum, 0);
    const tokenCount = responses.reduce((sum, response) => sum + response.tokenCount, 0);
    return lossSum / Math.max(1, tokenCount);
  }

  async close(): Promise<void> {
    await Promise.all(this.workers.map((worker) => worker.terminate()));
  }

  private dispatch<T>(items: readonly T[], buildRequest: (share: T[]) => WorkerRequest): Promise<WorkerResponse[]> {
    const pending = this.workers
      .map((worker, workerIndex) => ({ worker, share: items.filter((_, index) => index % this.workers.length === workerIndex) }))
      .filter(({ share }) => share.length > 0)
      .map(({ worker, share }) => send(worker, buildRequest(share)));
    return Promise.all(pending);
  }
}

function send(worker: Worker, message: WorkerRequest): Promise<WorkerResponse> {
  return new Promise((resolve, reject) => {
    const onMessage = (response: WorkerResponse) => {
      worker.off("error", onError);
      resolve(response);
    };
    const onError = (error: Error) => {
      worker.off("message", onMessage);
      reject(error);
    };
    worker.once("message", onMessage);
    worker.once("error", onError);
    worker.postMessage(message);
  });
}

function spawnWorker(init: WorkerInit): Worker {
  const runningFromTypeScript = __filename.endsWith(".ts");
  const script = path.join(__dirname, runningFromTypeScript ? "batchWorker.ts" : "batchWorker.js");
  if (!runningFromTypeScript) {
    return new Worker(script, { workerData: init });
  }
  return new Worker(`require("tsx/cjs"); require(${JSON.stringify(script)});`, { eval: true, workerData: init });
}
