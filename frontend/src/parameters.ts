import type { AlgorithmVersionView } from "./api.generated";
import type { Draft } from "./draft";

type Schema = Record<string, unknown>;
type Scalar = Draft["parameters"][string];

export function object(value: unknown): Schema {
  return value && typeof value === "object" && !Array.isArray(value) ? value as Schema : {};
}

export function numeric(value: unknown) {
  return typeof value === "number" && Number.isFinite(value) ? value : undefined;
}

export function parameterProperties(version?: AlgorithmVersionView) {
  return object(object(version?.specification.parameter_schema).properties);
}

function accepts(property: Schema, value: Scalar) {
  if (Array.isArray(property.enum) && !property.enum.includes(value)) return false;
  if ("const" in property && property.const !== value) return false;
  switch (property.type) {
    case "boolean":
      return typeof value === "boolean";
    case "string": {
      if (typeof value !== "string") return false;
      const length = Array.from(value).length;
      if (length < (numeric(property.minLength) ?? 0) || length > (numeric(property.maxLength) ?? Infinity)) return false;
      if (typeof property.pattern !== "string") return true;
      try {
        return new RegExp(property.pattern, "u").test(value);
      } catch {
        return false;
      }
    }
    case "integer":
      if (!Number.isSafeInteger(value)) return false;
      break;
    case "number":
      break;
    default:
      return false;
  }

  if (typeof value !== "number" || !Number.isFinite(value)) return false;
  if (value < (numeric(property.minimum) ?? -Infinity) || value > (numeric(property.maximum) ?? Infinity) ||
    value <= (numeric(property.exclusiveMinimum) ?? -Infinity) || value >= (numeric(property.exclusiveMaximum) ?? Infinity)) {
    return false;
  }
  const multiple = numeric(property.multipleOf);
  return multiple === undefined || (multiple > 0 &&
    Math.abs(value / multiple - Math.round(value / multiple)) < 1e-10);
}

export function retainCompatibleParameters(
  parameters: Draft["parameters"], previous?: AlgorithmVersionView, next?: AlgorithmVersionView,
) {
  const source = parameterProperties(previous);
  const target = parameterProperties(next);
  const retained: Draft["parameters"] = {};
  const semanticKeys = ["type", "unit", "units", "title", "description", "format", "$ref"] as const;
  for (const [name, value] of Object.entries(parameters)) {
    const before = object(source[name]);
    const after = object(target[name]);
    if (semanticKeys.every((key) => before[key] === after[key]) && accepts(before, value) && accepts(after, value)) {
      retained[name] = value;
    }
  }
  return { retained, removed: Object.keys(parameters).length - Object.keys(retained).length };
}
