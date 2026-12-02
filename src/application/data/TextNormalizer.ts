const REPLACEMENTS: [RegExp, string][] = [
  [/\r\n?/g, "\n"],
  [/[\u00a0\u2007\u202f\t]/g, " "],
  [/[\u2018\u2019\u201a\u2032]/g, "'"],
  [/[\u201c\u201d\u201e\u2033]/g, '"'],
  [/[\u2013\u2014\u2212]/g, "-"],
  [/\u2026/g, "..."],
  [/ {2,}/g, " "],
  [/ +\n/g, "\n"],
  [/\n +/g, "\n"],
  [/\n{3,}/g, "\n\n"],
];

export function normalizeText(text: string): string {
  return REPLACEMENTS.reduce((current, [pattern, replacement]) => current.replace(pattern, replacement), text.normalize("NFC")).trim();
}
