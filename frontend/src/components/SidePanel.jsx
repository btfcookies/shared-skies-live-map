import { BREAKPOINTS, pm25ToEpaAqi } from "../utils/aqi.js";
import { useContext, useEffect, useMemo, useState, memo } from "react";
import { LanguageContext } from "../App";
import { t, translateCategory, translateHealth } from "../i18n";
import SidebarHeader from "./SidebarHeader.jsx";
import PmScale from "./PmScale.jsx";

function fmt(val, decimals = 1) {
  if (val == null || isNaN(val)) return "—";
  return Number(val).toFixed(decimals);
}

const DEFAULT_REFRESH_MIN = 15;
// Reference levels the reading is compared against (µg/m³).
const EPA_ANNUAL = 9;
const WHO_24H = 15;

// Re-renders itself once a minute so the age stays honest between polls,
// without re-rendering the rest of the panel.
function UpdatedAgo({ generatedAt, lang }) {
  const [now, setNow] = useState(() => Date.now());
  useEffect(() => {
    const id = setInterval(() => setNow(Date.now()), 60 * 1000);
    return () => clearInterval(id);
  }, []);
  const ts = Date.parse(generatedAt);
  if (Number.isNaN(ts)) return null;
  // Clamp: a client clock running behind the server would otherwise go negative.
  const min = Math.max(0, Math.floor((now - ts) / 60000));
  return min < 1 ? t(lang, "updated_just_now") : t(lang, "updated_minutes_ago", min);
}

function Credits({ lang }) {
  const credits = t(lang, "credits");
  return (
    <div className="credits">
      {t(lang, "credits_label")}:{" "}
      {credits.map((segments, i) => (
        <span className="credit-item" key={i}>
          {i > 0 && " · "}
          {segments.map((seg, j) => (typeof seg === "string" ? seg : (
            <a key={j} href={seg.href} target="_blank" rel="noreferrer">{seg.text}</a>
          )))}
        </span>
      ))}
    </div>
  );
}

// Signed distance from a reference level, coloured by which side it falls on.
function Delta({ label, value, reference }) {
  const diff = value == null ? null : value - reference;
  const tone = diff == null ? "" : diff > 0 ? "is-above" : "is-below";
  return (
    <div className="stat">
      <dt>{label}</dt>
      <dd className={tone} data-num>
        {diff == null ? "—" : `${diff > 0 ? "+" : "−"}${Math.abs(diff).toFixed(1)}`}
      </dd>
    </div>
  );
}

const PM25Hero = memo(function PM25Hero({ pm25, epaAqi, color, category, lang }) {
  const aqi = epaAqi ?? pm25ToEpaAqi(pm25);
  return (
    <section className="panel reading" style={{ "--cat": color }}>
      <h2 className="panel-title">{t(lang, "current_pm25")}</h2>
      <div className="reading-main">
        <div>
          <span className="pm25-number" data-num>{fmt(pm25, 2)}</span>
          <span className="unit">µg/m³</span>
        </div>
        <span className="cat-chip">{translateCategory(lang, category)}</span>
      </div>
      <PmScale value={pm25} />
      <dl className="stats">
        <div className="stat">
          <dt>{t(lang, "aqi_label")}</dt>
          <dd data-num>≈ {aqi}</dd>
        </div>
        <Delta label={t(lang, "vs_epa", EPA_ANNUAL)} value={pm25} reference={EPA_ANNUAL} />
        <Delta label={t(lang, "vs_who", WHO_24H)} value={pm25} reference={WHO_24H} />
      </dl>
    </section>
  );
});

const WEATHER_FIELDS = [
  { key: "temperature", label: "temperature", unit: "°F" },
  { key: "humidity", label: "humidity", unit: "%" },
  { key: "pressure", label: "pressure", unit: "hPa" },
  { key: "wind_speed", label: "wind", unit: "mph" },
];

const WeatherWidget = memo(function WeatherWidget({ weather, isLoading, isLocal, lang }) {
  return (
    <section className="panel">
      <h2 className="panel-title">
        <span>{t(lang, "current_conditions")}</span>
        {isLoading ? (
          <span className="panel-meta is-busy">{t(lang, "tooltip.updating")}</span>
        ) : isLocal && (
          <span className="panel-meta">{t(lang, "weather_local")}</span>
        )}
      </h2>
      <dl className="stats stats-4">
        {WEATHER_FIELDS.map(({ key, label, unit }) => (
          <div className="stat" key={key}>
            <dt>{t(lang, label)}</dt>
            <dd data-num>
              {!weather ? "—" : fmt(weather[key], 0)}
              {weather && <small>{unit}</small>}
            </dd>
          </div>
        ))}
      </dl>
    </section>
  );
});

const EJ_FIELD_KEYS = [
  "ejf_score",
  "pct_people_of_color",
  "pct_low_income",
  "traffic_proximity",
  "diesel_pm_proximity",
  "superfund_proximity",
];

function EJContext({ tract, lang }) {
  const ejFields = useMemo(() => {
    const labels = t(lang, "ej_fields");
    return EJ_FIELD_KEYS.map((key) => ({ key, ...labels[key] }));
  }, [lang]);

  const present = ejFields.filter((f) => tract[f.key] != null);
  if (!present.length) return null;

  return (
    <section className="panel">
      <h2 className="panel-title">
        <span>{t(lang, "ej_context")}</span>
        <span className="panel-meta">{t(lang, "ej_percentile")}</span>
      </h2>
      {present.map(({ key, label, desc }) => (
        <div className="bar-row" key={key} title={desc}>
          <span className="bar-label">{label}</span>
          <div className="bar-track has-median">
            <div className="bar-fill" style={{ width: `${Math.min(100, Math.max(0, tract[key]))}%` }} />
          </div>
          <span className="bar-value" data-num>{Math.round(tract[key])}</span>
        </div>
      ))}
      <details className="more">
        <summary>{t(lang, "definitions")}</summary>
        <dl className="defs">
          {present.map(({ key, label, desc }) => (
            <div key={key}>
              <dt>{label}</dt>
              <dd>{desc}</dd>
            </div>
          ))}
        </dl>
      </details>
    </section>
  );
}

function DistributionSummary({ tracts, lang }) {
  const stats = useMemo(() => {
    if (!tracts?.length) return null;
    const counts = {};
    BREAKPOINTS.forEach((b) => { counts[b.category] = 0; });
    tracts.forEach((tt) => {
      if (tt.category) counts[tt.category] = (counts[tt.category] ?? 0) + 1;
    });
    return { counts, total: tracts.length };
  }, [tracts]);

  if (!stats) return null;
  const { counts, total } = stats;

  const bands = BREAKPOINTS.filter((b) => counts[b.category] > 0);

  return (
    <section className="panel">
      <h2 className="panel-title">
        <span>{t(lang, "tract_distribution")}</span>
        <span className="panel-meta" data-num>{t(lang, "tracts_total", total.toLocaleString())}</span>
      </h2>
      <div className="stacked" aria-hidden="true">
        {bands.map((b) => (
          <span key={b.category} style={{ flexGrow: counts[b.category], background: b.color }} />
        ))}
      </div>
      <table className="data-table">
        <tbody>
          {bands.map((b) => (
            <tr key={b.category}>
              <th scope="row">
                <i className="key" style={{ background: b.color }} />
                {translateCategory(lang, b.category)}
              </th>
              <td className="dim" data-num>{b.label}</td>
              <td data-num>{counts[b.category].toLocaleString()}</td>
              <td data-num>{Math.round((counts[b.category] / total) * 100)}%</td>
            </tr>
          ))}
        </tbody>
      </table>
    </section>
  );
}

function LoadingSkeleton({ lang }) {
  return (
    <div className="loading-wrap" aria-busy="true" aria-live="polite">
      <div className="sk-row">
        <div className="skeleton sk-h" style={{ width: "40%" }} />
        <div className="skeleton sk-num" />
      </div>
      <div className="skeleton sk-bar" />
      <div className="skeleton sk-card" />
      <div className="skeleton sk-card" />
      <div className="loading-text">{t(lang, "loading_predictions")}</div>
    </div>
  );
}

export default function SidePanel({
  predictions,
  selectedTract,
  localWeather,
  onDeselect,
  refreshing = false,
  weatherLoading = false,
  error,
  statewide = false,
  visitCount,
}) {
  const { lang } = useContext(LanguageContext);
  const sources = predictions?.data_sources;
  const refreshMin = sources?.refresh_interval_min ?? DEFAULT_REFRESH_MIN;

  return (
    <aside className="sidebar-content">
      <SidebarHeader
        selectedTract={selectedTract}
        visitCount={visitCount}
        onDeselect={onDeselect}
        statewide={statewide}
      />

      {/* Once data exists it stays on screen; a failed background refresh just
          leaves the "Updated N min ago" line to age. */}
      {error && !predictions && (
        <div className="error-wrap" role="status">
          <strong>{t(lang, "predictions_error_title")}</strong>
          <br />
          {t(lang, "predictions_error_body")}
        </div>
      )}

      {!predictions && <LoadingSkeleton lang={lang} />}

      {selectedTract && (
        <>
          <PM25Hero
            pm25={selectedTract.pm25}
            epaAqi={selectedTract.epa_aqi}
            color={selectedTract.color}
            category={selectedTract.category}
            lang={lang}
          />
          <p className="advice" style={{ "--cat": selectedTract.color }}>
            {translateHealth(lang, selectedTract.category) || selectedTract.health_msg}
          </p>
          <WeatherWidget
            weather={localWeather || predictions?.weather}
            isLoading={weatherLoading}
            isLocal={Boolean(localWeather)}
            lang={lang}
          />
          <EJContext tract={selectedTract} lang={lang} />
        </>
      )}

      {!selectedTract && predictions && (
        <div className="overview-body">
          <PM25Hero
            pm25={predictions.avg_pm25}
            epaAqi={predictions.avg_epa_aqi}
            color={predictions.avg_info?.color ?? "#10b981"}
            category={predictions.avg_info?.category ?? "Good"}
            lang={lang}
          />
          <p className="advice" style={{ "--cat": predictions.avg_info?.color ?? "#10b981" }}>
            {translateHealth(lang, predictions.avg_info?.category) || predictions.avg_info?.health_msg}
          </p>
          <DistributionSummary tracts={predictions.tracts} lang={lang} />
          <WeatherWidget weather={predictions.weather} isLoading={false} lang={lang} />
          <p className="hint">{t(lang, "use_search")}</p>
        </div>
      )}

      <div className="sidebar-footer">
        {sources && (
          <div
            className={`live-badge ${sources.using_live_neighbors ? "is-live" : "is-fallback"}`}
            role="status"
          >
            {sources.using_live_neighbors
              ? <>
                  {t(lang, "live_badge_live")}
                  {sources.live_purpleair_sensors > 0 && (
                    <> · {t(lang, "live_sensors_note", sources.live_purpleair_sensors.toLocaleString())}</>
                  )}
                </>
              : t(lang, "live_badge_fallback")}
          </div>
        )}
        {predictions?.generated_at && (
          <div className="last-updated" data-num>
            <UpdatedAgo generatedAt={predictions.generated_at} lang={lang} />
            {" · "}{t(lang, "refresh_note", refreshMin)}
            {refreshing && (
              <span className="refresh-indicator" aria-live="polite">{t(lang, "refreshing")}</span>
            )}
          </div>
        )}
        <Credits lang={lang} />
        <div>
          {lang === "es" ? "Creado por" : "Built by"}{" "}
          <a
            href="https://sharedskiesinitiative.org/real-time-map"
            target="_blank"
            rel="noreferrer"
          >
            Shared Skies Initiative
          </a>
        </div>
      </div>
    </aside>
  );
}
