import { useContext } from "react";
import { LanguageContext } from "../App";
import { t } from "../i18n";
import { BREAKPOINTS } from "../utils/aqi";

/**
 * Shared sidebar header used by both the Map tab (SidePanel) and the Sensors
 * tab (SensorPlacement): brand row with the EN | ES toggle, then the current
 * scope (statewide, or the selected tract with a back button) and the visit
 * counter.
 */
export default function SidebarHeader({ selectedTract, visitCount, onDeselect, statewide = true }) {
  const { lang, setLang } = useContext(LanguageContext);
  const displayName = statewide
    ? (lang === "es" ? "Todo Texas" : "All of Texas")
    : (lang === "es" ? "Resumen de la región" : "Region Overview");
  const countyName = selectedTract?.county
    ? selectedTract.county.replace(/ County$/i, "")
    : "";

  return (
    <div className="sidebar-header">
      <div className="brand">
        <div className="brand-left">
          <span className="brand-mark" aria-hidden="true">
            {BREAKPOINTS.map((b) => <i key={b.category} style={{ background: b.color }} />)}
          </span>
          <span className="brand-name">Shared Skies Initiative</span>
        </div>
        <div className="lang-toggle" role="group" aria-label={t(lang, "lang_selector_aria")}>
          {["en", "es"].map((code) => (
            <button
              key={code}
              type="button"
              className={`lang-btn ${lang === code ? "active" : ""}`}
              onClick={() => setLang(code)}
              aria-pressed={lang === code}
            >{code.toUpperCase()}</button>
          ))}
        </div>
      </div>
      <div className="scope">
        {selectedTract && onDeselect && (
          <button
            type="button"
            className="back-btn"
            onClick={onDeselect}
            aria-label={t(lang, "back_to", displayName)}
            title={t(lang, "back_to", displayName)}
          >
            <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.2" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
              <line x1="19" y1="12" x2="5" y2="12" />
              <polyline points="12 19 5 12 12 5" />
            </svg>
          </button>
        )}
        <span className="scope-name">
          {selectedTract
            ? `${lang === "es" ? "Tracto" : "Tract"} ${selectedTract.geoid?.slice(-6)}${countyName ? ` · ${countyName}` : ""}`
            : t(lang, "brand_tagline_all")}
        </span>
        {visitCount != null && (
          <span className="visit-counter" title={t(lang, "visits_tooltip")} data-num>
            {t(lang, "visits_label", visitCount.toLocaleString())}
          </span>
        )}
      </div>
    </div>
  );
}
