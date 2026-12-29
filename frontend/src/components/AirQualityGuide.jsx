import { useContext } from "react";
import { LanguageContext } from "../App";
import { t } from "../i18n";
import { BREAKPOINTS } from "../utils/aqi";
import PmScale from "./PmScale.jsx";

export default function AirQualityGuide() {
  const { lang } = useContext(LanguageContext);

  return (
    <div className="guide">
      <section className="panel">
        <h2 className="panel-title">
          <span>PM2.5</span>
          <span className="panel-meta">µg/m³</span>
        </h2>
        <p className="subtitle">{t(lang, "guide_intro")}</p>
        <PmScale />
        {BREAKPOINTS.map((b) => {
          const key = b.category.toLowerCase();
          return (
            <details className="more level" key={key}>
              <summary>
                <i className="key" style={{ background: b.color }} />
                <span>{t(lang, `guide.levels.${key}.name`)}</span>
                <span className="level-range" data-num>{b.label}</span>
              </summary>
              <p>{t(lang, `guide.levels.${key}.description`)}</p>
              <p className="level-who">{t(lang, `guide.levels.${key}.who`)}</p>
            </details>
          );
        })}
      </section>

      <section className="panel">
        <h2 className="panel-title">{t(lang, "guide.cadence_title")}</h2>
        <table className="data-table">
          <tbody>
            {t(lang, "guide.cadence").map(([input, every]) => (
              <tr key={input}>
                <th scope="row">{input}</th>
                <td data-num>{every}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </section>

      <section className="panel">
        <details className="more">
          <summary>{t(lang, "guide.why_title")}</summary>
          <p>{t(lang, "guide.why_body")}</p>
        </details>
        <details className="more">
          <summary>{t(lang, "guide.about_title")}</summary>
          <p>{t(lang, "guide.about_body")}</p>
        </details>
      </section>
    </div>
  );
}
