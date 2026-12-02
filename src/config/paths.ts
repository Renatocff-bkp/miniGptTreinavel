import path from "node:path";

export type ProjectPaths = {
  rawCorpus: string;
  processedCorpus: string;
  artifacts: string;
  checkpoint: string;
};

export function resolveProjectPaths(root: string = process.cwd(), checkpointFile?: string): ProjectPaths {
  const artifacts = path.join(root, "artifacts");
  return {
    rawCorpus: path.join(root, "data", "raw"),
    processedCorpus: path.join(root, "data", "processed"),
    artifacts,
    checkpoint: checkpointFile ? path.resolve(root, checkpointFile) : path.join(artifacts, "tinygpt.json"),
  };
}
