const residueCodes = "ACDEFGHIKLMNPQRSTVWY";
export const draftSequenceLimit = 16_384;

export function plainSequence(text: string): string | undefined {
  const letters = text.replace(/[\s\u0085\u001c-\u001f]/g, "");
  if (/[^a-z]/i.test(letters)) return;
  const normalized = letters.toUpperCase();
  for (const code of normalized) if (!residueCodes.includes(code)) return;
  return normalized;
}

export function parseSequencePaste(text: string): { sequence: string } | { error: string } {
  const lines = text.trim().split(/\r\n?|\n/);
  let sequence = text;
  if (lines[0]?.startsWith(">")) {
    if (!lines[0].slice(1).trim() || lines.slice(1).some((line) => line.trimStart().startsWith(">"))) {
      return { error: "Paste one FASTA record with a header and a sequence." };
    }
    sequence = lines.slice(1).join("");
  }
  const normalized = plainSequence(sequence);
  return normalized ? { sequence: normalized } : { error: "Use the 20 standard amino acid letters." };
}

export function reorderSequence(sequence: string, from: number, boundary: number) {
  if (from < 0 || from >= sequence.length || boundary < 0 || boundary > sequence.length) return;
  const residue = sequence[from];
  const remainder = sequence.slice(0, from) + sequence.slice(from + 1);
  const index = boundary > from ? boundary - 1 : boundary;
  return { sequence: remainder.slice(0, index) + residue + remainder.slice(index), index };
}
