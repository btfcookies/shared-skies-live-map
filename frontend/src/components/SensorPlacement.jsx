import { useContext, useEffect, useState, memo } from "react";
import { LanguageContext } from "../App";
import { t } from "../i18n";
import SidebarHeader from "./SidebarHeader.jsx";

// Only used if an older backend omits methods.quantum_annealing.weights;
// mirrors W_COVERAGE/W_ERROR/W_EJ/W_PM25 in backend/quantum/qubo_solver.py.
const DEFAULT_WEIGHTS = { coverage: 0.30, error: 0.20, ej: 0.30, pm25: 0.20 };
const WEIGHT_KEYS = ["coverage", "error", "ej", "pm25"];
const DEFAULT_TOTAL_TRACTS = 6896;
const DEFAULT_NUM_SENSORS = 25;
const SLOW_NOTICE_MS = 8000;

const SUPERSCRIPT_DIGITS = "⁰¹²³⁴⁵⁶⁷⁸⁹";

// "5.7 × 10⁷⁰" for n-choose-k, summed in log space so it never overflows.
function formatCombinations(n, k) {
  if (!(n >= k && k > 0)) return null;
  let lg = 0;
  for (let i = 1; i <= k; i++) lg += Math.log10((n - k + i) / i);
  let exp = Math.floor(lg);
  let mantissa = Math.pow(10, lg - exp);
  if (mantissa.toFixed(1) === "10.0") { mantissa = 1; exp += 1; }
  const sup = String(exp).split("").map((d) => SUPERSCRIPT_DIGITS[d]).join("");
  return `${mantissa.toFixed(1)} × 10${sup}`;
}

// Weights as whole-number percentages of their sum, so the copy and the bars
// stay right even if the solver's weights don't add up to exactly 1.
function weightPercents(weights) {
  const w = weights && WEIGHT_KEYS.every((k) => typeof weights[k] === "number")
    ? weights
    : DEFAULT_WEIGHTS;
  const total = WEIGHT_KEYS.reduce((sum, k) => sum + w[k], 0) || 1;
  return Object.fromEntries(WEIGHT_KEYS.map((k) => [k, Math.round((w[k] / total) * 100)]));
}

const Metric = memo(function Metric({ label, value, unit, sub, tone }) {
  return (
    <div className={`metric tone-${tone}`}>
      <dt>{label}</dt>
      <dd data-num>
        {value}
        {unit && <small>{unit}</small>}
      </dd>
      {sub && <dd className="metric-sub" data-num>{sub}</dd>}
    </div>
  );
});

function QuartileColumn({ label, data }) {
  if (!data) return null;
  return (
    <div className="column">
      <span className="column-value" data-num>{data.pct}%</span>
      <div className="column-track">
        <div className="column-fill" style={{ height: `${data.pct}%` }} />
      </div>
      <span className="column-label">{label}</span>
      {data.total != null && (
        <span className="column-detail" data-num>{data.covered}/{data.total}</span>
      )}
    </div>
  );
}

// A 0-1 priority score as a percentage over a short bar.
function ScoreCell({ value, kind, title }) {
  const pct = Math.min(100, (value || 0) * 100);
  return (
    <span className="score-cell" title={title} data-num>
      {pct.toFixed(0)}
      <span className="bar-track"><span className={`bar-fill ${kind}`} style={{ width: `${pct}%` }} /></span>
    </span>
  );
}

export default function SensorPlacement({
  quantumData,
  loading,
  error,
  onRetry,
  onViewSensor,
  selectedTract,
  onDeselect,
  visitCount,
}) {
  const { lang } = useContext(LanguageContext);
  // The first solve after a cold start is slow; say so instead of spinning
  // silently.
  const [slow, setSlow] = useState(false);
  useEffect(() => {
    if (!loading) { setSlow(false); return; }
    const id = setTimeout(() => setSlow(true), SLOW_NOTICE_MS);
    return () => clearTimeout(id);
  }, [loading]);

  const sharedHeader = (
    <SidebarHeader
      selectedTract={selectedTract}
      visitCount={visitCount}
      onDeselect={onDeselect}
      statewide={true}
    />
  );

  if (loading) {
    return (
      <>
        {sharedHeader}
        <div className="qm-loading" aria-busy="true" aria-live="polite">
          <span className="spinner" aria-hidden="true" />
          <div className="qm-loading-text">{t(lang, "quantum.loading")}</div>
          <div className="qm-loading-detail">{t(lang, "quantum.loading_detail")}</div>
          {slow && <div className="qm-loading-detail">{t(lang, "quantum.loading_slow")}</div>}
        </div>
      </>
    );
  }

  if (error) {
    return (
      <>
        {sharedHeader}
        <div className="qm-error">
          <strong>{t(lang, "quantum.error")}</strong>
          <code>{error}</code>
          {onRetry && (
            <button type="button" className="qm-retry-btn" onClick={onRetry}>
              {t(lang, "quantum.retry")}
            </button>
          )}
        </div>
      </>
    );
  }

  const quantum = quantumData?.methods?.quantum_annealing;
  if (!quantum) return sharedHeader;

  const quantumCov = quantum.coverage || {};
  const quantumTracts = quantum.selected_tracts || [];
  const ejQuartiles = quantumCov.coverage_by_ej_quartile || {};
  // Top-level num_sensors is the requested k; the method's num_sensors is how
  // many well-spaced sites the solver could actually place.
  const numSensors = quantumData.num_sensors ?? DEFAULT_NUM_SENSORS;
  const numPlaced = quantum.num_sensors ?? quantumTracts.length;
  const totalTracts = quantumData.num_total_tracts ?? DEFAULT_TOTAL_TRACTS;
  const numCandidates = quantum.num_candidates;
  const weights = weightPercents(quantum.weights);
  // The solver's method_display is English-only, so other languages get the
  // localized label.
  const methodDisplay = (lang === "en" && quantum.method_display) || t(lang, "quantum.quantum_annealing");

  return (
    <div className="qm-container">
      {sharedHeader}

      <section className="panel">
        <h2 className="panel-title panel-title-lg">{t(lang, "quantum.title")}</h2>
        <p className="subtitle">{t(lang, "quantum.subtitle")}</p>
        <ul className="map-key" data-num>
          {quantumData.num_existing_sensors > 0 && (
            <li>
              <i className="dot dot-existing" />
              {t(lang, "quantum.existing_sensors", quantumData.num_existing_sensors.toLocaleString())}
            </li>
          )}
          <li><i className="dot dot-new" />{t(lang, "quantum.legend_new")}</li>
          <li><i className="dot dot-top" />{t(lang, "quantum.legend_top")}</li>
        </ul>
        <dl className="metrics">
          <Metric
            label={t(lang, "quantum.num_sensors")}
            value={numPlaced}
            sub={t(lang, "quantum.of_target", numSensors)}
            tone="blue"
          />
          <Metric
            label={t(lang, "quantum.coverage")}
            value={quantumCov.pct_covered}
            unit="%"
            sub={
              quantumCov.new_covered != null
                ? `+${quantumCov.new_covered} ${t(lang, "quantum.new_suffix")}`
                : `${quantumCov.covered_count}/${quantumCov.total_tracts}`
            }
            tone="teal"
          />
          <Metric
            label={t(lang, "quantum.avg_distance")}
            value={quantumCov.avg_distance_miles}
            unit="mi"
            tone="amber"
          />
          <Metric
            label={t(lang, "quantum.max_gap")}
            value={quantumCov.max_distance_miles}
            unit="mi"
            tone="coral"
          />
        </dl>
      </section>

      <section className="panel">
        <h2 className="panel-title">{t(lang, "quantum.coverage_by_ej")}</h2>
        <div className="columns">
          <QuartileColumn label={t(lang, "quantum.q1_low")}  data={ejQuartiles["Q1 (Low EJ)"]} />
          <QuartileColumn label={t(lang, "quantum.q2")}      data={ejQuartiles["Q2"]} />
          <QuartileColumn label={t(lang, "quantum.q3")}      data={ejQuartiles["Q3"]} />
          <QuartileColumn label={t(lang, "quantum.q4_high")} data={ejQuartiles["Q4 (High EJ)"]} />
        </div>
      </section>

      <section className="panel">
        <h2 className="panel-title">{t(lang, "quantum.method")}</h2>
        <table className="data-table">
          <tbody>
            <tr>
              <td colSpan={2} className="method-name">{methodDisplay}</td>
            </tr>
            {numCandidates > 0 && (
              <tr>
                <th scope="row">{t(lang, "quantum.candidates")}</th>
                <td data-num>{numCandidates.toLocaleString()}</td>
              </tr>
            )}
            {typeof quantum.feasible === "boolean" && (
              <tr>
                <th scope="row">{t(lang, "quantum.constraint")}</th>
                <td className={quantum.feasible ? "is-below" : "is-above"} data-num>
                  {quantum.feasible
                    ? t(lang, "quantum.feasible_yes", numSensors)
                    : t(lang, "quantum.feasible_no", numPlaced, numSensors)}
                </td>
              </tr>
            )}
          </tbody>
        </table>
        <h3 className="sub-title">{t(lang, "quantum.weights")}</h3>
        <div className="stacked" aria-hidden="true">
          {WEIGHT_KEYS.map((k) => (
            <span key={k} className={`weight-${k}`} style={{ flexGrow: weights[k] }} />
          ))}
        </div>
        <ul className="weight-key">
          {WEIGHT_KEYS.map((k) => (
            <li key={k}>
              <i className={`key weight-${k}`} />
              <span>{t(lang, `quantum.weight_names.${k}`)}</span>
              <b data-num>{weights[k]}%</b>
            </li>
          ))}
        </ul>
      </section>

      <section className="panel">
        <h2 className="panel-title">{t(lang, "quantum.recommended_locations")}</h2>
        <div className="sensor-row sensor-head" aria-hidden="true">
          <span>#</span>
          <span>{t(lang, "quantum.tract")}</span>
          <span title={t(lang, "quantum.ej_abbr_title")}>{t(lang, "quantum.ej_abbr")}</span>
          <span title={t(lang, "quantum.cov_abbr_title")}>{t(lang, "quantum.cov_abbr")}</span>
          <span>{t(lang, "quantum.composite")}</span>
        </div>
        <div className="sensor-list">
          {quantumTracts.slice(0, numSensors).map((s) => {
            const county = s.county ? s.county.replace(/ County$/i, "") : "";
            return (
              <div
                className="sensor-row sensor-item"
                key={s.geoid}
                onClick={() => onViewSensor?.(s)}
                role="button"
                tabIndex={0}
                onKeyDown={(e) => e.key === "Enter" && onViewSensor?.(s)}
                aria-label={t(lang, "quantum.view_tract", s.geoid?.slice(-6), county)}
              >
                <span className={`sensor-rank${s.placement_rank <= 3 ? " is-top" : ""}`} data-num>
                  {s.placement_rank}
                </span>
                <span className="sensor-place">
                  <b data-num>{s.geoid?.slice(-6)}</b>
                  <span>{county} {t(lang, "tooltip.county_suffix")}</span>
                </span>
                <ScoreCell value={s.ej_priority} kind="ej" title={t(lang, "quantum.ej_abbr_title")} />
                <ScoreCell value={s.coverage_need} kind="cov" title={t(lang, "quantum.cov_abbr_title")} />
                <b className="sensor-score" data-num>{((s.composite_score || 0) * 100).toFixed(0)}</b>
              </div>
            );
          })}
        </div>
      </section>

      <section className="panel">
        <details className="more">
          <summary>{t(lang, "quantum.tab_intro_title")}</summary>
          <p>
            {t(lang, "quantum.tab_intro_body", {
              k: numSensors,
              n: totalTracts.toLocaleString("en-US"),
              existing: quantumData.num_existing_sensors > 0
                ? quantumData.num_existing_sensors.toLocaleString("en-US")
                : null,
            })}
          </p>
        </details>
        <details className="more">
          <summary>{t(lang, "quantum.what_is")}</summary>
          <p>
            {t(lang, "quantum.what_is_body", {
              k: numSensors,
              n: totalTracts.toLocaleString("en-US"),
              total: formatCombinations(totalTracts, numSensors),
              candidates: numCandidates > numSensors ? numCandidates.toLocaleString("en-US") : null,
              candidateTotal: formatCombinations(numCandidates, numSensors),
            })}
          </p>
        </details>
        <details className="more">
          <summary>{t(lang, "quantum.why_ej")}</summary>
          <p>{t(lang, "quantum.why_ej_body", weights)}</p>
        </details>
      </section>
    </div>
  );
}
