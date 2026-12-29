import { BREAKPOINTS, pm25ToGaugePct } from "../utils/aqi.js";

// Same axis as pm25ToGaugePct: 0-20 µg/m³, with High open-ended past the end.
const SCALE_MAX = 20;
const BOUNDS = BREAKPOINTS.map((b) => Math.min(b.max, SCALE_MAX));

/** Banded PM2.5 axis; `value` (µg/m³) places a marker on it. */
export default function PmScale({ value }) {
  return (
    <div className="scale" aria-hidden="true">
      <div className="scale-track">
        {BREAKPOINTS.map((b, i) => (
          <span key={b.category} style={{ flexGrow: BOUNDS[i] - (BOUNDS[i - 1] ?? 0), background: b.color }} />
        ))}
        {value != null && <i className="scale-marker" style={{ left: `${pm25ToGaugePct(value)}%` }} />}
      </div>
      <div className="scale-ticks">
        {[0, ...BOUNDS].map((v) => (
          <span key={v} style={{ left: `${(v / SCALE_MAX) * 100}%` }}>
            {v === SCALE_MAX ? `${v}+` : v}
          </span>
        ))}
      </div>
    </div>
  );
}
