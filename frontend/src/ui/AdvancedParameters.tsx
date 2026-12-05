import type { AlgorithmVersionView } from "../api.generated";
import type { Draft } from "../draft";
import { numeric, object, parameterProperties } from "../parameters";
import { ModalAction } from "./primitives";

type Scalar = string | number | boolean;

function isScalar(value: unknown): value is Scalar {
  return typeof value === "string" || typeof value === "boolean" || typeof value === "number";
}

export function AdvancedParameters({ version, parameters, onChange }: {
  version?: AlgorithmVersionView;
  parameters: Draft["parameters"];
  onChange: (parameters: Draft["parameters"]) => void;
}) {
  const specification = version?.specification;
  const schema = object(specification?.parameter_schema);
  const fields = Object.entries(parameterProperties(version));
  const required = Array.isArray(schema.required) ? schema.required : [];

  function clear(name: string) {
    const next = { ...parameters };
    delete next[name];
    onChange(next);
  }

  return (
    <ModalAction title="Advanced" description={fields.length === 0 ? "No parameters available." : undefined}>
      {fields.length > 0 && (
        <>
          <div className="parameter-fields">
            {fields.map(([name, raw]) => {
              const property = object(raw);
              const type = property.type;
              const options = Array.isArray(property.enum) ? property.enum.filter(isScalar) : [];
              const label = typeof property.title === "string" ? property.title : name;
              const unit = typeof property.unit === "string" ? property.unit : null;
              const description = typeof property.description === "string" ? property.description : "";
              const fallback = isScalar(property.default) ? String(property.default) : "";
              const value = parameters[name];
              const min = numeric(property.minimum);
              const max = numeric(property.maximum);
              const requiredField = required.includes(name);
              const common = { value: String(value ?? ""), required: requiredField && !fallback };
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
                      const choice = choices.find((option) => String(option) === selected);
                      if (choice === undefined) clear(name);
                      else onChange({ ...parameters, [name]: choice });
                    }}>
                      <option value="">{fallback ? "Default (" + fallback + ")" : "Select"}</option>
                      {(options.length ? options : [true, false]).map((option) => (
                        <option key={String(option)} value={String(option)}>{String(option)}</option>
                      ))}
                    </select>
                  ) : (
                    <input {...common} className="line-input"
                      type={type === "string" ? "text" : "number"}
                      min={min} max={max}
                      step={type === "number" ? "any" : type === "integer" ? 1 : undefined}
                      placeholder={fallback}
                      onChange={(event) => {
                        const entered = event.target.value;
                        if (!entered) clear(name);
                        else onChange({ ...parameters, [name]: type === "string" ? entered : Number(entered) });
                      }}
                    />
                  )}
                  {description && <small className="muted">{description}</small>}
                </label>
              );
            })}
          </div>
          <div className="parameter-footer">
            {typeof specification?.default_policy_version === "string" &&
              <small className="muted">Defaults {specification.default_policy_version}</small>}
            <button className="text-action" type="button" onClick={() => onChange({})}>Reset defaults</button>
          </div>
        </>
      )}
    </ModalAction>
  );
}
