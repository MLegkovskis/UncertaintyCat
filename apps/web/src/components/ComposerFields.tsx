import { type ComponentPropsWithoutRef, type ReactNode, useId } from "react";

type FieldCopy = { label: string; help?: ReactNode };

type NumberSettingProps = FieldCopy & Omit<ComponentPropsWithoutRef<"input">, "id" | "type" | "value" | "onChange"> & {
  value: number | null | undefined;
  onChange: (value: number) => void;
};

export function NumberSetting({ label, help, value, onChange, ...input }: NumberSettingProps) {
  const id = useId();
  return (
    <div className="composer-field">
      <label htmlFor={id}>{label}</label>
      <input
        {...input}
        id={id}
        type="number"
        value={value != null && Number.isFinite(value) ? value : ""}
        onChange={(event) => onChange(event.target.valueAsNumber)}
        aria-describedby={help ? `${id}-help` : undefined}
      />
      {help && <small id={`${id}-help`}>{help}</small>}
    </div>
  );
}

export function SelectSetting({ label, help, ...select }: FieldCopy & Omit<ComponentPropsWithoutRef<"select">, "id">) {
  const id = useId();
  return (
    <div className="composer-field">
      <label htmlFor={id}>{label}</label>
      <select {...select} id={id} aria-describedby={help ? `${id}-help` : undefined} />
      {help && <small id={`${id}-help`}>{help}</small>}
    </div>
  );
}
