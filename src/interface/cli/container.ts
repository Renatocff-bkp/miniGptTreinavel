import { LoadedModel } from "../../application/model/ModelCheckpoint";
import { LoadModel } from "../../application/use-cases/LoadModel";
import { resolveProjectPaths } from "../../config/paths";
import { FileCorpusRepository } from "../../infrastructure/FileCorpusRepository";
import { JsonCheckpointRepository } from "../../infrastructure/JsonCheckpointRepository";
import { TrainingReportWriter } from "../../infrastructure/TrainingReportWriter";

export function createContainer(checkpointFile?: string) {
  const paths = resolveProjectPaths(process.cwd(), checkpointFile);
  const corpus = new FileCorpusRepository({ rawDirectory: paths.rawCorpus, processedDirectory: paths.processedCorpus });
  const checkpoints = new JsonCheckpointRepository(paths.checkpoint);
  const reports = new TrainingReportWriter(paths.checkpoint);
  return {
    paths,
    corpus,
    checkpoints,
    reports,
    loadModel: (): LoadedModel => new LoadModel(checkpoints).execute(),
  };
}
