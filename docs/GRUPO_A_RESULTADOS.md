# T12 · Informe final del Grupo A

## 1. Estado inicial del proyecto

C1 estaba ejecutado y documentado. Se verificaron los 146 archivos del manifiesto del artefacto original y se recalcularon AP, FP y FN de las 30 combinaciones a partir de los scores archivados. El trabajo partió de `44da11e`, borrador de A1 y A2 basado en la revisión científica `93180e7`. O2 aportaba un antecedente externo con una semilla y búsqueda quick. El borrador de Grupo A carecía de workflow y de resultados completos.

Se usaron como fuentes el DOCX de la tesis, PI14, PI15, la matriz y la figura de C1. La auditoría detalla las diferencias del extractor temporal, las políticas de entrenamiento y la correspondencia de dimensiones. La adscripción formal C4 sigue pendiente del asesor. [Auditoría y matriz metodológica](GRUPO_A_AUDITORIA.md) · [C1 original](https://github.com/alvaroRimbaud/behavioral-anomaly-detection-wallets/actions/runs/46482886889)

## 2. Implementación

| Archivos | Cambio |
|---|---|
| `run_group_a.py`, `group_a_protocol.py` | Reutilización del simulador, los entrenadores y el evaluador C1. A1 ejecuta la ablación nativa 6/10/12 y el contraste de extracción armonizada 6/10. A2 modifica la copia de la historia que alimenta el perfil congelado y conserva el flujo de operaciones para Raw, train, validation y test. |
| `download_momtsim_original.py` | Catálogo público verificable de Mendeley v2, comprobación de tamaño y hash fijado al fichero de O2. |
| `consolidate_group_a.py` | Integridad de checkpoints, cobertura esperada, pares por transacción/usuario, bootstrap, agregación, comparación B0/C1, curvas PR, gráficas y tablas. |
| `.github/workflows/group-a.yml`, `group_a_matrix.py`, `requirements-group-a.lock` | Despacho por experimento, semillas, detectores, representaciones y niveles. Runners Ubuntu estándar, caché, logs y artefactos. Dependencias ancladas a la versión de C1. |
| `tests/test_group_a.py` | Pruebas de contaminación anidada, control B0, armonización, invariancia ante cambio de etiquetas de test, verificación de checkpoints y reanudación. |
| `evidence/group_a_c1_reference/`, `docs/GRUPO_A_AUDITORIA.md` | Referencias C1 verificadas byte por byte, procedencia, resultados históricos, matriz de dimensiones e instrucciones de reproducción. |

El diseño armonizado discretiza el reloj de T12 a pasos horarios para aplicar las mismas fórmulas de O2 a los seis predictores Raw compartidos y a las cuatro extensiones individualizadas. El contraste nativo de T12 preserva las fórmulas de C1. Todas las configuraciones pasan por la misma rejilla C1 para su detector. El candidato y el umbral se seleccionan por separado en validation de cada condición.

## 3. Ejecución experimental

| Bloque | Completadas | Previstas | Cobertura |
|---|---:|---:|---:|
| A1 T12 nativo y armonizado | 75 | 75 | 100 % |
| A1 MoMTSim | 30 | 30 | 100 % |
| A2 contaminación del warm-up | 90 | 90 | 100 % |
| Total | **195** | **195** | **100 %** |

Se aprobaron 19 pruebas en Codex Cloud y GitHub Actions. El smoke de GitHub completó 39 combinaciones funcionales de la semilla 42. La corrida full completó los 15 jobs experimentales y los 150 contrastes. El tiempo transcurrido fue 38 min 51 s. La suma de tiempos de los 18 jobs fue 150 min 9 s, de los cuales 129,19 min corresponden a los procesos Python en los jobs experimentales. El pico RSS por proceso fue 0,91 GiB. El job más largo duró 12 min 14 s. Los 16 artefactos de la corrida ocupan 34,37 MB comprimidos.

Las ejecuciones usaron runners estándar de un repositorio público. GitHub documenta que ese cómputo es gratuito. La consulta de facturación de la cuenta devolvió HTTP 403. El catálogo de Mendeley que usaba el borrador devolvía 401. Se sustituyó por el endpoint público de la página del depósito y se verificó el hash del archivo de O2. El transporte Git HTTPS rechazó la credencial del entorno. La API Git de GitHub publicó la misma revisión y validó el SHA. [Política de GitHub Actions](https://docs.github.com/en/billing/concepts/product-billing/github-actions) · [MoMTSim v2, CC BY 4.0](https://doi.org/10.17632/zhj366m53p.2)

### A1 · Ablación interna y contraste externo

| Detector | AP Raw T12 | AP Hybrid reducido | AP Hybrid completo | ΔAP reducido − Raw | ΔAP completo − reducido |
|---|---:|---:|---:|---:|---:|
| IF | 0,04544 | 0,12900 | 0,23216 | +0,08356 | +0,10316 |
| AE | 0,08953 | 0,20278 | 0,33202 | +0,11325 | +0,12925 |
| LOF | 0,05776 | 0,17405 | 0,34396 | +0,11628 | +0,16991 |

Las cifras son medias de las semillas 42–46. En T12, los 15 IC de ΔAP reducido − Raw y los 15 IC de ΔAP completo − reducido excluyeron cero por el lado positivo. Con extracción armonizada, los 15 IC de Hybrid − Raw también fueron positivos y los ΔAP medios fueron +0,07825 para IF, +0,10604 para AE y +0,12250 para LOF. Los IC se calculan en cada test por separado.

| Detector | AP Raw MoMTSim | AP Hybrid MoMTSim | ΔAP medio ± DE | Cambio relativo medio de AP T12 armonizado | Cambio relativo medio de AP MoMTSim |
|---|---:|---:|---:|---:|---:|
| IF | 0,22349 | 0,22323 | −0,00025 ± 0,00567 | +155,92 % | −0,08 % |
| AE | 0,20521 | 0,21849 | +0,01329 ± 0,02792 | +134,37 % | +7,52 % |
| LOF | 0,16587 | 0,17067 | +0,00480 ± 0,00000 | +224,09 % | +2,90 % |

El cambio relativo se calculó por semilla frente a su Raw y luego se promedió. Los 15 IC de MoMTSim incluyen cero. La muestra hash del 5 % retuvo 132 iniciadores elegibles por historia inicial. En test quedaron 20 406 operaciones, 93 iniciadores y 4 198 fraudes (20,57 %), frente al 2 % de anomalías ATO de T12. Cada detector se reentrenó en su dataset. El train de MoMTSim contiene el 24,74 % de fraude natural y el warm-up el 23,75 %. Las cinco semillas de ajuste usan la misma muestra externa. En particular, LOF es determinista en esa muestra, y las bandas varían por el remuestreo por usuario. El patrón externo no confirma la consistencia interna. La alineación entre el generador T12 y los predictores, la granularidad, el filtro de historial y el significado de las etiquetas limitan la comparación. MoMTSim proporciona un contraste entre generadores sintéticos.
### A2 · Contaminación del historial de perfil

| Contaminación efectiva | IF AP / F1 | AE AP / F1 | LOF AP / F1 |
|---|---:|---:|---:|
| 0 % | 0,23216 / 0,28476 | 0,33202 / 0,38247 | 0,34396 / 0,37491 |
| 1 % | 0,23576 / 0,28152 | 0,32774 / 0,37024 | 0,33563 / 0,38123 |
| 2 % | 0,24038 / 0,29442 | 0,32553 / 0,35864 | 0,33534 / 0,38215 |
| 5 % | 0,24131 / 0,28015 | 0,30467 / 0,34704 | 0,33324 / 0,38177 |
| 10 % | 0,24053 / 0,27543 | 0,31699 / 0,35688 | 0,32649 / 0,37153 |
| 20 % | 0,25991 / 0,31512 | 0,32332 / 0,36961 | 0,33209 / 0,36722 |

Al 20 %, IF ganó +0,02775 de AP media (+12,06 % relativo) y +0,03036 de F1 frente a B0. El ΔAP fue positivo en cinco semillas y dos IC por semilla excluyeron cero. AE perdió −0,00870 de AP (−2,41 % relativo), con la caída media más grande al 5 % (−0,02735). LOF perdió −0,01186 de AP (−3,45 % relativo) al 20 %, con su caída media más grande al 10 % (−0,01747). Estas trayectorias muestran respuestas distintas y variación no monótona.

Al 20 %, los FP/FN medios de IF pasaron de 51,6/83,0 a 44,6/81,2. Para AE pasaron de 6,2/82,6 a 11,8/82,4. Para LOF pasaron de 10,4/82,2 a 9,8/83,0. Las tablas por semilla conservan el umbral elegido en validation, precision, recall, presupuestos de alerta y cuantiles de score por clase. El reajuste de hiperparámetros y del umbral es parte de la política C1 repetida por condición. Las magnitudes de score se interpretan en la escala del ajuste que las produjo.

Los seis escenarios modificaron 0, 150, 300, 750, 1 500 y 3 000 de las 15 000 operaciones de warm-up por semilla. Entre 127 y 135 usuarios fueron afectados al 1 % y entre 499 y 500 al 20 %. Se cotejó que las mutaciones de cada nivel fueran un prefijo idéntico del nivel siguiente en cada semilla. Al 20 %, el cambio absoluto medio de la mediana de intervalo fue de 1,2504 horas. La cantidad de dispositivos distintos cambió 0,5544 en promedio por perfil. La susceptibilidad observada corresponde al mutador ATO y a la distribución de intensidades usada. El train conservó las 24 500 transacciones normales y las particiones posteriores conservaron identidad y etiquetas.

## 4. Validación científica

Los 150 contrastes se evaluaron con 1 000 remuestreos válidos por usuario y semilla. Los 500 usuarios de cada test interno y los 93 iniciadores del test externo fueron las unidades de remuestreo. Las medias y DE entre semillas se interpretan descriptivamente. Con cinco semillas internas, la prueba bilateral exacta de inversión de signos tiene p mínimo 0,0625. Los IC por semilla son puntuales, condicionales al test y sin ajuste conjunto por multiplicidad. Los resultados externos comparten una muestra y el experimento se limita a generadores sintéticos, al historial disponible y a las condiciones evaluadas.

B0 reprodujo las 15 combinaciones C1 de Hybrid completo, incluyendo hashes de las transacciones, hiperparámetros, métricas y umbrales dentro de la tolerancia registrada. El cotejo adicional A1 Raw/Hybrid completo reprodujo 29 de 30 combinaciones con el criterio estricto que incluye umbral. En AE Raw de la semilla 42, el umbral pasó de 1,722749 a 1,722771. Coincidieron AP, F1, precision, recall, top-k, FP y FN. C1 se ejecutó en Intel Xeon 6975P-C para esa semilla y A1 en AMD EPYC 7763. La diferencia máxima observada entre scores de prueba fue 0,000089 y la correlación de Spearman fue 0,999999995. Al reconstruir el AE seleccionado en Codex Cloud sobre otro AMD EPYC, se reprodujo el umbral 1,722771285931 con los mismos datos e hiperparámetros. La evidencia es consistente con variación de punto flotante entre plataformas.

En el cotejo entre A1 Hybrid completo y A2 B0, las transacciones, los hiperparámetros y todas las métricas de clasificación coincidieron en las 15 combinaciones. La serialización exacta de la matriz de características dio huellas distintas en las semillas 42 y 45, ambas con AMD EPYC 7763 en A1. Se reprodujeron ambas huellas de A1 al desactivar las rutas AVX-512 de NumPy en Codex Cloud. El cotejo documenta la variación de punto flotante entre rutas de ejecución. Esta prueba diagnóstica se hizo fuera de la corrida oficial.

## 5. Evidencia reproducible

- **Pull request** en borrador desde `experiments/group-a-closure` hacia `main`. [PR #1](https://github.com/alvaroRimbaud/behavioral-anomaly-detection-wallets/pull/1)
- **Commit experimental** `400d95107f5e0814e2876982fde61a46e390e92e`. [Código ensayado](https://github.com/alvaroRimbaud/behavioral-anomaly-detection-wallets/tree/400d95107f5e0814e2876982fde61a46e390e92e)
- **Run 46549909111** con matriz completa, 18 jobs exitosos y ZIP consolidado 15442302637. Los hashes de los 16 ZIP se validaron con la API. Las 195 filas y los 150 contrastes coinciden con los artefactos individuales. [Workflow](https://github.com/alvaroRimbaud/behavioral-anomaly-detection-wallets/actions/runs/46549909111) · [ZIP consolidado](https://github.com/alvaroRimbaud/behavioral-anomaly-detection-wallets/actions/runs/46549909111/artifacts/15442302637)
- **Run 46549799888** de smoke. [Workflow](https://github.com/alvaroRimbaud/behavioral-anomaly-detection-wallets/actions/runs/46549799888) · [ZIP de smoke](https://github.com/alvaroRimbaud/behavioral-anomaly-detection-wallets/actions/runs/46549799888/artifacts/15440672544)
- **Tablas, JSON, figuras y checksums** se conservan en el repositorio. Los perfiles por usuario, curvas PR y logs completos están en Actions. [Evidencia publicada](../evidence/group_a_final/)
- **Reproducción web** por Actions → **T12 Grupo A - A1 y A2** → **Run workflow** → `experiments/group-a-closure`. Para toda la matriz, elegir `profile=full` y dejar los demás campos vacíos. Para repetir el commit original, usar **Re-run all jobs** del run 46549909111. Para recuperar un job fallido, usar **Re-run failed jobs**. Descargar los ZIP en **Artifacts**. [Filtros, controles y reanudación](GRUPO_A_AUDITORIA.md#reproducción-en-github)

## 6. Estado final

Implementación, pruebas, ejecuciones full y verificación de resultados de A1 y A2 completadas. La matriz prevista quedó cubierta en su totalidad. El cotejo numérico documenta la diferencia de umbral del AE Raw de la semilla 42 y la variación de hashes de características por plataforma. La aceptación académica, C4 y la eventual integración de la PR corresponden a la revisión del tesista y el asesor. Los documentos académicos adjuntos quedan fuera de esta entrega de código y resultados.
