# Análisis de reseñas con Deep Learning — Back Market vs. su sector

Análisis NLP de reseñas de Trustpilot para responder una pregunta de negocio: **¿qué piensan de verdad los clientes de Back Market y cómo se compara con su competencia?**

A partir de 100 reseñas en texto libre de Back Market (marketplace de tecnología reacondicionada) y 5.496 reseñas de 68 competidores del sector *Electronics & Technology*, el análisis extrae el sentimiento, los temas de conversación y las áreas de mejora priorizadas.

## Resultados principales

- Back Market obtiene un **32% de reseñas positivas frente al 38% de media del sector** (puesto 49 de 69 empresas).
- Sus dos grandes fortalezas son **confianza en la marca** y **rapidez de entrega**, con más de 30 puntos por encima de la media del sector.
- Sus debilidades se concentran en la **post-venta**: devoluciones, atención al cliente y garantías.
- La matriz de priorización identifica las **devoluciones como quick win**: alta frecuencia en reseñas negativas y resolución operativa, no estructural.

## Metodología

1. **Limpieza y preprocesado** del texto (URLs, emojis, números, stopwords).
2. **Análisis de sentimiento** con BERT multilingüe de 5 niveles (`nlptown/bert-base-multilingual-uncased-sentiment`), que distingue intensidades en lugar de un binario positivo/negativo.
3. **Modelado de topics** con BERTopic, entrenado con las 5.596 reseñas del sector completo para que la comparativa entre empresas hable el mismo "idioma de topics".
4. **Sub-topics** de Back Market con NMF (calidad del producto, entrega, confianza, atención al cliente).
5. **Análisis de drivers**: Net Driver Score por área temática y gap frente al sector.
6. **Priorización**: clasificación de cada problema por frecuencia y tipo de resolución (operativa vs. estructural).

## Estructura del repositorio

```
├── analisis_empresa.ipynb            # Notebook completo del análisis
├── requirements.txt                  # Dependencias
└── data/
    ├── trustpilot-reviews-123k.csv.gz   # 123.181 reseñas de Trustpilot (1.680 empresas, 22 sectores)
    └── emp_100_reviews.xlsx             # Las 558 empresas con 100 reseñas
```

## Cómo ejecutarlo

```bash
pip install -r requirements.txt
jupyter notebook analisis_empresa.ipynb
```

El dataset está comprimido en gzip; pandas lo lee directamente:

```python
df = pd.read_csv("data/trustpilot-reviews-123k.csv.gz")
```

## Contexto

Proyecto del módulo de Deep Learning del Máster en Data Science & IA (Evolve). El notebook está diseñado para ser reutilizable: cambiando dos parámetros de configuración (`TARGET` y `CAT`) puede analizarse cualquier otra empresa del dataset.
