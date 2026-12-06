const engineNames = new Map([
  ["rosetta", "Rosetta"],
  ["quark", "QUARK"],
  ["rosetta-cm", "RosettaCM"],
]);

export function nativeEngineName(algorithm: string) {
  return engineNames.get(algorithm);
}
