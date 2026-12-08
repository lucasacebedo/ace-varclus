# Resumen de la documentación en español

`varclus-ace` recibe un dataset tabular mixto y ejecuta automáticamente cuatro capas:

1. preprocesamiento de variables numéricas, categóricas, booleanas, fechas y missing;
2. representación supervisada sin leakage cuando existe una variable respuesta válida;
3. clustering de variables redundantes;
4. selección de uno o dos representantes por cluster.

El uso recomendado es:

```python
from varclus_ace import VarClusACE

selector = VarClusACE()
X_train_sel = selector.fit_transform(X_train, y_train)
X_test_sel = selector.transform(X_test)
```

## Qué decide automáticamente

- WOE cross-fitted para clasificación binaria;
- WOE one-vs-rest para multiclase;
- target mean regularizado para regresión;
- escalado robusto y frecuencia cuando no hay target utilizable;
- tratamiento explícito de missing y categorías raras;
- descarte de variables constantes, completamente vacías e identificadores categóricos sin señal OOF;
- modo de clustering `balanced` o `fast` según la dimensionalidad activa;
- peso relativo entre representatividad estructural y poder predictivo;
- uno o dos representantes por cluster.

## Documentos centrales

- [Especificación matemática](MATHEMATICAL_SPECIFICATION.md): todas las fórmulas exactas.
- [Preprocesamiento](PREPROCESSING.md): WOE, target encoding, missing y categóricas.
- [Variable clustering](VARIABLE_CLUSTERING.md): matriz de correlación, autovalores, rotación y reasignación.
- [Opciones de clustering](CLUSTERING_OPTIONS.md): la llamada por defecto sigue en correlación y componente principal, y divide por $n$. Centroide, covarianza, proportion y el scoring de observaciones son opciones.
- [Configuración automática](AUTO_DEFAULTS.md): umbrales concretos utilizados por default.
- [Referencia de API](API_REFERENCE.md): parámetros, métodos y atributos.
- [Diagnósticos](DIAGNOSTICS.md): interpretación de los outputs.
- [Ejemplo con 150 variables](EXAMPLE_150_VARIABLES.md): pantallazo lógico completo de un caso hipotético.
- [Estado real de implementación](IMPLEMENTATION_STATUS.md): diferencia entre lo que funciona hoy, incluido el backend Rust/GPU, y lo que sigue en roadmap.
- [Baseline de dependencias](DEPENDENCIES.md): versiones estables verificadas en diciembre de 2026 para Python, Rust, documentación y CI.

La documentación principal está en inglés para mantener el repositorio utilizable por una comunidad amplia. Este resumen sirve como guía de navegación y conserva la terminología técnica relevante en español.
