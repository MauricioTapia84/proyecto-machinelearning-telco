# Telco Customer Churn · Evaluación Parcial N°3

Proyecto de clasificación supervisada para ordenar clientes según su riesgo histórico de abandono y apoyar la priorización de revisiones de retención. El modelo no automatiza campañas, no demuestra causalidad y el score del SVM no es una probabilidad calibrada.

## 1. Objetivo y resultado principal

La pregunta de negocio es: **¿podemos priorizar clientes con mayor riesgo histórico de churn cuando la capacidad de revisión es limitada?** Se prioriza Recall porque un falso negativo puede ser más costoso que revisar un cliente que finalmente permanece; la relación de costos aún no está cuantificada comercialmente.

El flujo vigente selecciona un **SVM lineal balanceado**, ajustado por Optuna, sin SMOTE. Parte de 46 columnas transformadas, elimina redundancias con un filtro de correlación absoluta mayor que 0,95 y aplica `SequentialFeatureSelector` para conservar 10 columnas. `LogisticRegression` balanceada se usa como estimador estable de screening para SFS; `LinearRegression` permanece disponible solo como opción explícita de compatibilidad.

Resultado vigente sobre test reservado:

| Modelo | Variables | Accuracy | Recall | Precision | F1 | ROC-AUC |
|---|---:|---:|---:|---:|---:|---:|
| SVM ajustado por Optuna | 10 | 74.02% | 82.89% | 50.65% | 62.88% | 85.13% |

El test vigente tiene 1.409 filas y 374 abandonos reales. La matriz de confusión es `[[733, 302], [64, 310]]`: el modelo detectó 310 abandonos y omitió 64. Los 302 falsos positivos representan el costo operativo de priorizar Recall.

### Evaluación comparativa del muestreo real 1:1

Como análisis adicional de sensibilidad, se evaluó un submuestreo reproducible sin SMOTE ni duplicación: se conservaron los 1.486 casos reales de churn del train y se seleccionaron aleatoriamente 1.486 casos reales de permanencia, descartando temporalmente 2.645 permanencias. El experimento conserva un 1:1 entre clases y usa semilla fija.

| Estrategia | Recall CV | Precision CV | F1 CV | ROC-AUC CV | Recall test | Precision test | F1 test | ROC-AUC test |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Pesos balanceados, train completo | 80.69% | 49.82% | 61.58% | 84.32% | 82.89% | 50.65% | 62.88% | 85.13% |
| Muestreo real 1:1 sin pesos | 79.47% | 73.80% | 76.51% | 83.94% | 81.55% | 50.50% | 62.37% | 85.17% |

En test con umbral por defecto, el muestreo 1:1 obtuvo 305 verdaderos positivos, 299 falsos positivos, 69 falsos negativos y 736 verdaderos negativos. Frente al modelo canónico reducido, perdió 5 verdaderos positivos y omitió 3 abandonos adicionales.

**Conclusión:** el muestreo 1:1 entrega resultados muy cercanos en test y una precision/F1 mayores dentro de su propia muestra balanceada por CV, pero reduce el Recall CV 1.22 puntos y descarta cerca del 47% de los casos de permanencia del train. Además, una sola submuestra aleatoria puede aumentar la sensibilidad a la semilla. Por estas razones no sustituye a `class_weight='balanced'` ni al artefacto canónico vigente.

## 2. Datos y calidad

Se utiliza el dataset público Telco Customer Churn, con 7.043 registros, 19 predictores originales y `Churn` como objetivo binario. Hay 1.869 abandonos (26,54%). `TotalCharges` llegó como texto y contiene 11 espacios en blanco, asociados a `tenure = 0`. Se excluye `customerID` por ser un identificador. Se encontraron 22 perfiles repetidos ignorando el identificador; la deduplicación se aplica solo en train y no implica que los registros sean necesariamente la misma persona.

El EDA muestra mayor churn descriptivo en contratos mes a mes y clientes de menor antigüedad. `tenure` y `TotalCharges` presentan correlación 0,826. Estas relaciones generan hipótesis, pero no prueban causalidad. Los boxplots por `Churn` son evidencia descriptiva y no una regla automática de selección.

## 3. Transformaciones según distribución

| Variable o grupo | Tratamiento | Justificación |
|---|---|---|
| `TotalCharges` | Conversión a numérico, imputación de respaldo, Yeo-Johnson y estandarización | Sesgo derecho alto; no se aplica `StandardScaler` directamente al valor crudo. |
| `tenure` | Imputación mediana y `StandardScaler` | Sesgo bajo y escala numérica distinta. |
| `MonthlyCharges` | Imputación mediana y `StandardScaler` | Sesgo leve; se requiere principalmente escala comparable. |
| `SeniorCitizen` | Moda y One-Hot Encoding | Es una categoría binaria, no una magnitud continua. |
| Categóricas nominales | Moda y One-Hot Encoding | Evita imponer orden artificial. |

Los parámetros se ajustan con entrenamiento. El CSV crudo solo se usa para generar las matrices procesadas; el modelado consume `data/processed/`.

## 4. Contrato de train/test y fuga

La generación de datos canónica es:

```powershell
conda activate telco-ml-2
python scripts\generate_split.py
```

El holdout se genera por perfil: train tiene 5.617 filas y test 1.409. La deduplicación ocurre únicamente en train. Las transformaciones se ajustan con train y se aplican a test sin volver a aprender parámetros sobre test.

Durante la selección y el entrenamiento, [src/train.py](src/train.py), [src/modeling.py](src/modeling.py) y [scripts/evaluate_reduced_features.py](scripts/evaluate_reduced_features.py) cargan solo `data/processed/train/`. La matriz procesada de test se carga después del ajuste final para generar el reporte. Test no interviene en el filtro de correlación, SFS, comparación de modelos ni Optuna.

## 5. Flujo completo

```powershell
conda activate telco-ml-2
python scripts\generate_split.py
python scripts\evaluate_reduced_features.py
python scripts\run_project.py
```

- [src/processed_data.py](src/processed_data.py): partición, deduplicación y matrices procesadas.
- [src/pipeline.py](src/pipeline.py): transformaciones por distribución.
- [src/modeling.py](src/modeling.py): correlación, SFS, comparación y selección.
- [src/train.py](src/train.py): entrenamiento y evaluación final.
- [scripts/evaluate_reduced_features.py](scripts/evaluate_reduced_features.py): evidencia de reducción.
- [scripts/run_project.py](scripts/run_project.py): entrada oficial para persistir el modelo.
- [output/modelos/telco_churn_pipeline.joblib](output/modelos/telco_churn_pipeline.joblib): artefacto actual.
- [scripts/evaluate_ensemble_models.py](scripts/evaluate_ensemble_models.py): Voting soft y Stacking comparados por CV y test.
- [output/resultados/comparacion_ensambles_cv.csv](output/resultados/comparacion_ensambles_cv.csv): métricas CV de ensambles.
- [output/resultados/comparacion_ensambles_test.csv](output/resultados/comparacion_ensambles_test.csv): métricas test de ensambles.

El artefacto actual admite matrices procesadas con las columnas seleccionadas y perfiles raw mediante `src/inference.py`, que aplica la limpieza y el preprocesamiento antes de puntuar. El API valida el contrato de entrada y utiliza el artefacto persistido en `output/modelos/telco_churn_pipeline.joblib`.

## 5.1 Interfaz y despliegue local

La interfaz integrada está disponible en `http://localhost:8000/` y está diseñada como dashboard narrativo para público administrativo y técnico.

- No requiere un identificador de cliente para evaluar el perfil.
- Incluye ejemplos seleccionables que completan y evalúan los datos automáticamente.
- Presenta gauge de aproximación, score, umbral operativo, recomendación y métricas históricas.
- Explica cada resultado sin presentar el score sigmoid como probabilidad calibrada.
- Es responsive para escritorio, tablet y móvil.

Ejecutar con Docker:

```powershell
docker compose up --build -d
docker compose ps
```

Direcciones verificadas:

- `/`: dashboard español integrado.
- `/health`: estado del servicio y artefacto cargado.
- `/predict`: predicción sin `customer_id`.
- `/docs`: documentación Swagger.
- `/openapi.json`: contrato OpenAPI.

## 6. Variables seleccionadas

```text
power__TotalCharges
standard__tenure
categorical__MultipleLines_No
categorical__InternetService_Fiber optic
categorical__InternetService_No
categorical__StreamingTV_No
categorical__StreamingMovies_No
categorical__Contract_Month-to-month
categorical__PaperlessBilling_No
categorical__PaymentMethod_Electronic check
```

La matriz de correlación está en [output/resultados/matriz_correlacion_train.csv](output/resultados/matriz_correlacion_train.csv), la selección en [output/resultados/seleccion_variables_sfs.csv](output/resultados/seleccion_variables_sfs.csv) y la comparación completa/reducida en [output/resultados/comparacion_variables_reducidas.csv](output/resultados/comparacion_variables_reducidas.csv). El gráfico de boxplots es [output/graficos/boxplots_variables_seleccionadas_vs_churn.png](output/graficos/boxplots_variables_seleccionadas_vs_churn.png).

## 7. Resultados verificados y permanencia

En el test reservado de 1.409 clientes existen 374 casos reales de abandono. La matriz final del modelo es:

|  | Predicción permanece | Predicción abandono |
|---|---:|---:|
| Real permanece | 733 verdaderos negativos | 302 falsos positivos |
| Real abandono | 64 falsos negativos | 310 verdaderos positivos |

El modelo detectó 310 de 374 abandonos reales al umbral por defecto del clasificador: Recall 82.89%. La precisión fue 50.65% y produjo 302 falsas alertas sobre permanencia. El diagnóstico cuantil 75 seleccionó 362 clientes en test, con 229 TP y 133 FP; el umbral permanece provisional.

Hallazgos por permanencia y error:

- Contrato mes a mes: 80.18% de falsos positivos.
- Fibra óptica: 56.86% de falsos positivos.
- Antigüedad de 49+ meses: 9.95% de falsos positivos y 41.03% de Recall.
- SeniorCitizen: 93.39% de Recall y 61.11% de falsos positivos.
- Adultos no SeniorCitizen: 84.19% de Recall y 32.15% de falsos positivos.

El umbral operativo actual no supera ningún score de test y está pendiente de recalibración.

## 8. Interpretación y límites

Recall 0.828877 significa que el modelo detectó 310 de los 374 abandonos reales del test al umbral por defecto del clasificador. La precisión 0.506536 y los 302 falsos positivos muestran el costo de priorizar la detección. El score es `decision_function`, no probabilidad calibrada.

PCA y K-Means quedan como comparación exploratoria. K-Means no predice churn individual y no define una política de contacto. Las auditorías por grupo son descriptivas y no certifican equidad. El siguiente paso es validar en una cohorte temporal o externa y medir una intervención mediante una prueba controlada.

## 9. Documentación y reproducibilidad

- [docs/guia_defensa_ep3.md](docs/guia_defensa_ep3.md): guía técnica EP3 y respuestas de defensa.
- [docs/presentacion_ep3.md](docs/presentacion_ep3.md): guion EP3 para 10 minutos.
- [docs/revision_integral_ep2.md](docs/revision_integral_ep2.md): confirmación de coherencia entre etapas.
- [docs/checklist.md](docs/checklist.md): requisitos y pendientes.
- [docs/estructura_proyecto.md](docs/estructura_proyecto.md): organización de carpetas.
- [notebooks/01_EDA_y_Limpieza.ipynb](notebooks/01_EDA_y_Limpieza.ipynb): EDA y limpieza.
- [notebooks/02_Modelado_y_Evaluacion_ejecutado.ipynb](notebooks/02_Modelado_y_Evaluacion_ejecutado.ipynb): selección y evaluación ejecutada.

El entorno oficial se declara en [environment.yml](environment.yml) y la resolución Windows x64 en [environment-win-64.lock.txt](environment-win-64.lock.txt). La suite vigente contiene 28 pruebas automatizadas; esto no reemplaza validación externa ni un piloto comercial.

## 10. Ensambles EP3

Se implementaron Voting soft y Stacking con Logistic Regression, Random Forest, Gradient Boosting y SVM. Ambos se compararon usando train exclusivamente y CV estratificada.

| Modelo | Recall CV | Recall test | Precision test | ROC-AUC test |
|---|---:|---:|---:|---:|
| SVM ajustado por Optuna | 80.69% | 82.89% | 50.65% | 85.13% |
| Stacking | 78.06% | 78.61% | 52.50% | 85.23% |
| Voting soft | 67.09% | 68.45% | 59.95% | 85.29% |

### Criterio para conservar el SVM

Stacking mejora ROC-AUC en 0.10 puntos porcentuales y reduce Recall 4.28 puntos. Voting mejora ROC-AUC 0.16 puntos y reduce Recall 14.44 puntos. Como el KPI declarado prioriza detectar churn, el ensamble no reemplaza al SVM canónico.

### Prevención de fuga

El split se genera por perfil, las transformaciones se ajustan con train y test se carga después de selección, SFS, comparación y Optuna. Los ensambles no usan test para ajustar hiperparámetros ni umbrales.

### Sesgos y límites

Las métricas por grupo son descriptivas y usan intervalos Wilson 95%. Deben excluirse inferencias causales o afirmaciones automáticas de equidad. Grupos pequeños requieren advertencia de soporte y validación adicional.

### Desempeño histórico vs impacto comercial

La matriz actual describe un holdout histórico. TP, FP y FN no demuestran retención efectiva. El impacto comercial requiere costo real, capacidad, piloto controlado y medición posterior con tratamiento/control.

Lazy Predict se utilizó como exploración inicial opcional. No decidió el modelo final: la selección canónica se confirmó con validación cruzada, Recall como prioridad y Optuna sobre el SVM lineal.

### Título sugerido de portada

**Reducir hasta 82.89% del abandono detectable mediante priorización con Machine Learning**

Este título describe un potencial histórico máximo, no una reducción comprobada. Según la matriz vigente, el modelo detectó 310 de 374 abandonos reales. Si todos esos 310 clientes fueran identificados y retenidos completamente, podrían evitarse 310 abandonos: una reducción de 82.89% respecto de los abandonos reales del test. Permanecerían 64 abandonos no detectados. La tasa del test bajaría teóricamente de 26.54% a 4.54% solo bajo la hipótesis completa de retención, sin costo ni piloto real.

## 11. Matriz de confusión y cálculo de reducción potencial

La matriz de confusión actual es:

|  | Predicción permanece | Predicción abandono |
|---|---:|---:|
| Real permanece | 733 verdaderos negativos | 302 falsos positivos |
| Real abandono | 64 falsos negativos | 310 verdaderos positivos |

La reducción potencial se calcula como el porcentaje de abandonos detectados sobre el total de abandonos reales en el test. Con 310 abandonos detectados, la reducción sería:

\[(310 \text{ abandonos detectados} / 374 \text{ abandonos reales}) \times 100 = 82.89\%\]

Esto implica que, teóricamente, se podría reducir el churn en un 82.89% si todos los clientes identificados como de alto riesgo fueran retenidos. Sin embargo, esto no considera el costo ni la viabilidad de retener a todos esos clientes.

El potencial máximo histórico sería retener 310 abandonos detectados, pero esto requiere una eficacia de retención del 100%, que no se ha demostrado. El 82.89% describe Recall, no una tasa real de reducción futura.

## Aprendizaje no supervisado

PCA redujo y visualizó la estructura del dataset. K-Means exploró segmentos sin utilizar la variable `Churn`.

El gráfico del codo comparó K=1 a K=10 y registró una inercia de 10.414,93 con cuatro clusters. Se seleccionaron cuatro grupos como elección exploratoria y reproducible, no como reclasificación automática ni predicción de abandono.

Evidencia:
- `output/graficos/22_kmeans_metodo_del_codo.png`
- `output/graficos/23_kmeans_segmentacion_exploratoria.png`
- `output/resultados/kmeans_metodo_del_codo.csv`

### Decisión de optimización Optuna

Optuna optimizó exclusivamente `C` del SVM lineal. `C` controla el compromiso entre margen amplio y penalización de errores: un valor alto ajusta más al entrenamiento y puede aumentar sobreajuste; un valor bajo favorece regularización y margen más amplio.

Se dejaron fijos:

- `kernel='linear'`.
- `class_weight='balanced'`.
- `random_state=42`.
- `probability=False`, preservando `decision_function`.
- Sin SMOTE.
- Recall como objetivo principal y ROC-AUC como métrica secundaria.

El valor vigente es `C=0.1683454924600351`. Otros parámetros disponibles como `tol`, `max_iter`, `cache_size` y `shrinking` no se optimizaron porque no eran el foco principal de capacidad predictiva y habrían ampliado innecesariamente el espacio de búsqueda.

| Parámetro | Estado | Motivo |
|---|---|---|
| `C` | Optimizado por Optuna | Equilibrio entre margen y penalización |
| `kernel` | Fijo en `linear` | SVM lineal canónico |
| `class_weight` | Fijo en `balanced` | Compensa desbalance sin SMOTE |
| `probability` | Fijo en `False` | Conserva `decision_function` |
| `random_state` | Fijo en 42 | Reproducibilidad |
| `tol`, `max_iter`, `cache_size`, `shrinking` | Disponibles, no optimizados | Convergencia y configuración técnica; no objetivo principal |
