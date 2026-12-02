import { parseArgs, ParseArgsConfig } from "node:util";

export class UsageError extends Error {}

type OptionValues = Record<string, string | boolean | undefined>;
type Options = NonNullable<ParseArgsConfig["options"]>;

export function parseCommandArguments(argv: string[], options: Options): OptionValues {
  try {
    return parseArgs({ args: argv, options, strict: true, allowPositionals: false }).values as OptionValues;
  } catch (error) {
    throw new UsageError((error as Error).message);
  }
}

type NumberRule = { integer?: boolean; min?: number; max?: number };

export function readNumber(values: OptionValues, name: string, fallback: number, rule: NumberRule = {}): number {
  const raw = values[name];
  if (raw === undefined) return fallback;
  const value = Number(raw);
  const invalid =
    typeof raw !== "string" ||
    raw.trim() === "" ||
    !Number.isFinite(value) ||
    (rule.integer && !Number.isInteger(value)) ||
    (rule.min !== undefined && value < rule.min) ||
    (rule.max !== undefined && value > rule.max);
  if (invalid) {
    const range = [rule.min !== undefined ? `>= ${rule.min}` : "", rule.max !== undefined ? `<= ${rule.max}` : ""]
      .filter(Boolean)
      .join(" e ");
    throw new UsageError(
      `--${name} recebeu "${String(raw)}", mas espera ${rule.integer ? "um inteiro" : "um número"}${range ? ` ${range}` : ""}.`,
    );
  }
  return value;
}

export function readString(values: OptionValues, name: string, fallback: string): string {
  const raw = values[name];
  return typeof raw === "string" ? raw : fallback;
}

export function unescapeControlCharacters(text: string): string {
  return text.replace(/\\n/g, "\n").replace(/\\t/g, "\t");
}
