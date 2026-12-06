import type { AlgorithmVersionView, ExecutionBudget } from "../api.generated";
import type { ParameterValues } from "../draft";
import { executionBudgetFields, numeric, object, parameterGroups, parameterProperties, parameterProperty } from "../parameters";
import { ModalAction } from "./primitives";

type Scalar = string | number | boolean;

function isScalar(value: unknown): value is Scalar {
  return typeof value === "string" || typeof value === "boolean" || typeof value === "number";
}

function ParameterFields({ version, schema, parameters, onChange, nested = false }: {
  version?: AlgorithmVersionView;
  schema: Record<string, unknown>;
  parameters: ParameterValues;
  onChange: (parameters: ParameterValues) => void;
  nested?: boolean;
}) {
  const required = Array.isArray(schema.required) ? schema.required : [];

  function set(name: string, value?: ParameterValues[string]) {
    const next = { ...parameters };
    if (value === undefined) delete next[name];
    else next[name] = value;
    onChange(next);
  }

  return Object.entries(object(schema.properties)).map(([name, raw]) => {
    const property = parameterProperty(raw, version);
    const type = property.type;
    const options = Array.isArray(property.enum) ? property.enum.filter(isScalar) : [];
    const label = typeof property.title === "string" ? property.title : name;
    const unit = typeof property.unit === "string" ? property.unit : null;
    const description = typeof property.description === "string" ? property.description : "";
    const fallback = isScalar(property.default) ? String(property.default) : "";
    const value = parameters[name];
    if (type === "object" && !nested) {
      return (
        <fieldset className="parameter-group" key={name}>
          <legend>{parameterGroups[name] ?? label}</legend>
          <ParameterFields nested version={version} schema={property}
            parameters={value && typeof value === "object" ? value : {}}
            onChange={(values) => set(name, Object.keys(values).length ? values : undefined)} />
        </fieldset>
      );
    }
    const min = numeric(property.minimum);
    const max = numeric(property.maximum);
    const common = { value: isScalar(value) ? String(value) : "", required: required.includes(name) && !fallback };
    if (!options.length && !["boolean", "integer", "number", "string"].includes(String(type))) {
      return <p className="muted" key={name}>{label} unavailable.</p>;
    }
    return (
      <label className="parameter-field" key={name}>
        <span>{label}{unit ? " (" + unit + ")" : ""}</span>
        {options.length > 0 || type === "boolean" ? (
          <select {...common} className="line-input" onChange={(event) => {
            const selected = event.target.value;
            const choices = options.length ? options : [true, false];
            set(name, choices.find((option) => String(option) === selected));
          }}>
            <option value="">{fallback ? "Default (" + fallback + ")" : "Select"}</option>
            {(options.length ? options : [true, false]).map((option) => (
              <option key={String(option)} value={String(option)}>{String(option)}</option>
            ))}
          </select>
        ) : (
          <input {...common} className="line-input" type={type === "string" ? "text" : "number"}
            min={min} max={max} step={type === "number" ? "any" : type === "integer" ? 1 : undefined}
            placeholder={fallback} onChange={(event) => {
              const entered = event.target.value;
              set(name, entered ? (type === "string" ? entered : Number(entered)) : undefined);
            }} />
        )}
        {description && <small className="muted">{description}</small>}
      </label>
    );
  });
}

export function AdvancedParameters({ version, parameters, onChange, budget, onBudgetChange }: {
  version?: AlgorithmVersionView;
  parameters: ParameterValues;
  onChange: (parameters: ParameterValues, resetBudget?: boolean) => void;
  budget?: Partial<ExecutionBudget>;
  onBudgetChange?: (budget: Partial<ExecutionBudget>) => void;
}) {
  const specification = version?.specification;
  const schema = object(specification?.parameter_schema);
  const limits = onBudgetChange ? executionBudgetFields(version).filter(({ min, max }) => min !== max) : [];
  const hasFields = Object.keys(parameterProperties(version)).length > 0 || limits.length > 0;

  return (
    <ModalAction title="Advanced" description={hasFields ? undefined : "No parameters available."}>
      {hasFields && (
        <>
          <div className="parameter-fields">
            {limits.length > 0 && <fieldset className="parameter-group">
              <legend>Sampling limits</legend>
              {limits.map(({ key, min, max, fallback }) => (
                <label className="parameter-field" key={key}>
                  <span>{key === "max_evaluations" ? "Scoring evaluations" : "Time limit (ms)"}</span>
                  <input className="line-input" type="number" step={1} min={min} max={max}
                    placeholder={String(fallback)} value={budget?.[key] ?? ""}
                    onChange={(event) => onBudgetChange?.({
                      ...budget,
                      [key]: event.target.value === "" ? undefined : event.target.valueAsNumber,
                    })} />
                </label>
              ))}
            </fieldset>}
            <ParameterFields version={version} schema={schema} parameters={parameters} onChange={onChange} />
          </div>
          <div className="parameter-footer">
            {typeof specification?.default_policy_version === "string" &&
              <small className="muted">Defaults {specification.default_policy_version}</small>}
            <button className="text-action" type="button" onClick={() => onChange({}, true)}>Reset defaults</button>
          </div>
        </>
      )}
    </ModalAction>
  );
}
