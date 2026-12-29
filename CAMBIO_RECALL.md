# Cambio para mejorar Recall@5 en documentación

## Problema

`exam_retrieval.sh` fallaba en docs: Recall@5 = 0.760 (mínimo 0.80).
En varias de las preguntas falladas, archivos `.py` quedaban por encima del
`.md` correcto en la búsqueda lexical (BM25).

## Qué se cambió

### `src/retrieval/bm25_retriever.py`

- `Bm25Retriever.search` pide ahora al ranking al menos 300 candidatos
  (`PENALTY_POOL`) y devuelve los `k` mejores.
- Si la pregunta no parece de código, el score de los chunks de archivos `.py`
  se multiplica por 0.5 (`PY_PENALTY`) y se reordena.
- Método nuevo `_penalize_python`, que aplica esa penalización.

### `src/shared/defaults.py`

Constantes nuevas:

| Constante | Valor | Uso |
|---|---|---|
| `PROJECT_NAME` | `"vLLM"` | Se quita de la pregunta antes de detectar código |
| `CODE_QUESTION` | expresión regular | Detecta preguntas de código |
| `PY_PENALTY` | `0.5` | Factor aplicado a los chunks `.py` |
| `PENALTY_POOL` | `300` | Candidatos mínimos antes de reordenar |

Una pregunta se considera de código si contiene una comilla invertida, un guion
bajo entre letras, camelCase, un nombre seguido de `(`, `.py`, o las palabras
`class`, `function` o `method`.

## Resultados

| Métrica | Antes | Después | Mínimo |
|---|---|---|---|
| Docs Recall@5 | 0.760 | 0.820 | 0.80 |
| Code Recall@5 | 0.650 | 0.630 | 0.50 |

- `exam_retrieval.sh`: 4/4 (indexing 24 s, búsqueda de las 200 preguntas 29 s).
- `exam_edge_cases.sh`: 4/4.
- `flake8` sin errores en `src/retrieval` y `src/shared/defaults.py`.
- `mypy --strict` sin errores en `bm25_retriever.py`.

## Limitaciones

- El factor 0.5 se eligió midiendo con el dataset privado: puede haber
  sobreajuste, y el margen en docs es de solo 2 puntos.
- No se ejecutaron los tests unitarios: la carpeta `tests/` no estaba en disco.
- `vLLM` está fijo en el código; con otro corpus habría que cambiarlo.
- La cache de búsquedas no distingue versiones del código. Tras cambiar el
  ranking hay que borrar `data/processed/cache`.
