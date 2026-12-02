import { parentPort, workerData } from "node:worker_threads";

import { accumulateGradients, sumLoss } from "../../application/training/BatchComputation";
import { TinyGPT } from "../../domain/model/TinyGPT";
import { flattenGradients, loadValues } from "../../domain/nn/ParameterVector";
import { WorkerInit, WorkerRequest, WorkerResponse } from "./messages";

const port = parentPort;
if (!port) {
  throw new Error("batchWorker precisa rodar dentro de uma worker thread.");
}

const model = new TinyGPT((workerData as WorkerInit).config);
const parameters = model.parameters();

port.on("message", (request: WorkerRequest) => {
  loadValues(parameters, request.parameters);

  if (request.kind === "loss") {
    const response: WorkerResponse = { ...sumLoss(model, request.windows), gradients: null };
    port.postMessage(response);
    return;
  }

  model.zeroGrad();
  const lossSum = accumulateGradients(model, request.windows, request.batchSize);
  const gradients = flattenGradients(parameters);
  const response: WorkerResponse = { lossSum, tokenCount: request.windows.length, gradients };
  port.postMessage(response, [gradients.buffer as ArrayBuffer]);
});
