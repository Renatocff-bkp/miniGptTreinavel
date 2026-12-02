const SHADES = [" ", "░", "▒", "▓", "█"];

export function visibleToken(text: string): string {
  return text.replace(/\n/g, "⏎").replace(/\t/g, "⇥").replace(/ /g, "·");
}

export function bar(value: number, max: number, width: number): string {
  const filled = max <= 0 ? 0 : Math.round((value / max) * width);
  return "█".repeat(filled) + " ".repeat(Math.max(0, width - filled));
}

export function shade(value: number): string {
  const index = Math.min(SHADES.length - 1, Math.floor(value * SHADES.length));
  return SHADES[Math.max(0, index)]!;
}

export function sparkline(values: readonly number[]): string {
  const ticks = "▁▂▃▄▅▆▇█";
  const min = Math.min(...values);
  const max = Math.max(...values);
  return values.map((value) => ticks[max === min ? 0 : Math.round(((value - min) / (max - min)) * (ticks.length - 1))]).join("");
}

export function percent(value: number): string {
  return `${(value * 100).toFixed(1)}%`;
}

export function duration(milliseconds: number): string {
  const totalSeconds = Math.round(milliseconds / 1000);
  const minutes = Math.floor(totalSeconds / 60);
  const seconds = String(totalSeconds % 60).padStart(2, "0");
  return `${minutes}:${seconds}`;
}

export function heading(title: string): string {
  return `\n${title}\n${"─".repeat(title.length)}`;
}
