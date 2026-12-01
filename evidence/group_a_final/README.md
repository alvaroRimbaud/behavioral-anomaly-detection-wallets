# Evidencia del Grupo A

La matriz completa tiene 195 combinaciones y 150 contrastes de AP. El commit que ejecutó GitHub Actions es `400d95107f5e0814e2876982fde61a46e390e92e`. El manifiesto documenta el run, los 18 jobs y los hashes SHA-256 de sus 16 artefactos. [Informe final](../../docs/GRUPO_A_RESULTADOS.md) · [GitHub Actions](https://github.com/alvaroRimbaud/behavioral-anomaly-detection-wallets/actions/runs/46549909111)

| Archivo | Contenido |
|---|---|
| `all_metrics.csv`, `all_metrics.json`, `aggregate.csv` | Métricas por configuración, semilla y modelo, más medias y DE. |
| `paired_contrasts.csv`, `contrast_summary.csv` | Cambios absolutos y relativos, IC bootstrap de ΔAP por semilla y resúmenes. |
| `coverage.json`, `missing.csv` | Cobertura por experimento y combinaciones pendientes. |
| `c1_comparison.csv`, `a1_full_vs_a2_b0.csv` | Cotejo con C1 y diagnóstico de reproducibilidad numérica entre runners. |
| `a1_mejora_relativa.csv`, `a1*.pdf` | Efecto incremental e intergenerador de las representaciones. |
| `a2_contaminacion.csv`, `a2-mutaciones-resumen.csv`, `a2_score_quantiles.csv`, `a2*.pdf` | Alcance y tasa de las mutaciones, sensibilidad, perfiles y scores. |
| `protocols.json`, `resources.csv`, `run_manifest.json`, `SHA256SUMS.txt` | Procedencia, dependencias, recursos, ejecuciones e integridad de esta carpeta. |

La colección completa de curvas Precision–Recall, gráficas PDF/PNG, perfiles por usuario y tablas se conserva en el ZIP consolidado. Los artefactos `ga-*` incluyen scores, mutaciones, búsqueda de hiperparámetros, métricas top-k y logs por job. [ZIP consolidado](https://github.com/alvaroRimbaud/behavioral-anomaly-detection-wallets/actions/runs/46549909111/artifacts/15442302637)
