import type { AlgorithmVersionView, ExecutionBudget } from "./api.generated";
import type { ParameterValue, ParameterValues } from "./draft";

type Schema = Record<string, unknown>;
type Scalar = Exclude<ParameterValue, ParameterValues>;

export const parameterGroups: Record<string, string> = {
  genetic: "Genetic algorithm",
  replica_exchange: "Replica exchange",
  annealing: "Simulated annealing",
};

export function object(value: unknown): Schema {
  return value && typeof value === "object" && !Array.isArray(value) ? value as Schema : {};
}

export function numeric(value: unknown) {
  return typeof value === "number" && Number.isFinite(value) ? value : undefined;
}

export function executionBudgetFields(version?: AlgorithmVersionView) {
  const specification = version?.specification;
  const defaults = object(specification?.default_budget);
  const maximums = object(specification?.max_budget);
  const keys = ["max_evaluations", "max_wall_ms"] as const;
  return keys.flatMap((key) => {
    const fallback = numeric(defaults[key]);
    return fallback === undefined ? [] : [{
      key,
      fallback,
      min: key === "max_evaluations" ? numeric(specification?.min_evaluations) ?? 1 : 1,
      max: numeric(maximums[key]),
    }];
  });
}

export function resolveExecutionBudget(
  version?: AlgorithmVersionView, overrides?: Partial<ExecutionBudget>,
): ExecutionBudget | null | undefined {
  if (overrides?.max_evaluations === undefined && overrides?.max_wall_ms === undefined) return;
  const fields = executionBudgetFields(version);
  if (fields.length !== 2) return;
  const budget = { max_evaluations: 0, max_wall_ms: 0 };
  for (const { key, fallback, min, max } of fields) {
    const value = overrides?.[key] ?? fallback;
    if (!Number.isSafeInteger(value) || value < min || (max !== undefined && value > max)) return null;
    budget[key] = value;
  }
  return budget;
}

export function parameterProperties(version?: AlgorithmVersionView) {
  return object(object(version?.specification.parameter_schema).properties);
}

export function parameterProperty(raw: unknown, version?: AlgorithmVersionView) {
  const property = object(raw);
  const schema = object(version?.specification.parameter_schema);
  const definition = typeof property.$ref === "string" && /^#\/\$defs\/\w+$/.test(property.$ref)
    ? object(object(schema.$defs)[property.$ref.split("/").at(-1)!]) : {};
  return { ...definition, ...property };
}

export function parameterValues(raw: Record<string, unknown>): ParameterValues {
  return Object.fromEntries(Object.entries(raw).flatMap(([name, value]): [string, ParameterValue][] => {
    if (typeof value === "string" || typeof value === "boolean" || typeof value === "number" && Number.isFinite(value)) {
      return [[name, value]];
    }
    return value && typeof value === "object" && !Array.isArray(value)
      ? [[name, parameterValues(object(value))]] : [];
  }));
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
  parameters: ParameterValues, previous?: AlgorithmVersionView, next?: AlgorithmVersionView,
) {
  const source = parameterProperties(previous);
  const target = parameterProperties(next);
  const retained: ParameterValues = {};
  const semanticKeys = ["type", "unit", "units", "title", "description", "format", "$ref"] as const;
  for (const [name, value] of Object.entries(parameters)) {
    const before = object(source[name]);
    const after = object(target[name]);
    if (typeof value !== "object" && semanticKeys.every((key) => before[key] === after[key]) &&
      accepts(before, value) && accepts(after, value)) {
      retained[name] = value;
    }
  }
  return { retained, removed: Object.keys(parameters).length - Object.keys(retained).length };
}
