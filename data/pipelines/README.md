# data/pipelines

Documentación de los pipelines de datos. **Estado: planificado; no hay
pipelines implementados ni desplegados.**

Pipelines previstos (por definir):

1. **Ingesta**: descarga controlada de datasets verificados hacia el
   almacenamiento en Azure (no se importa ningún dataset en esta etapa).
2. **Filtrado**: selección de subconjuntos, por ejemplo el filtrado en español
   de CATMuS/modern y OpenHand-Synth (pendiente).
3. **Normalización**: conversión a los esquemas de [`../schemas/`](../schemas/).
4. **Particiones**: separación en train/validation/test, manteniendo aparte la
   escritura humana de la sintética.

Cuando se implemente un pipeline, el código irá en `src/` y aquí quedará su
descripción, entradas, salidas y dependencias. Los datos que produzca no se
versionan.
