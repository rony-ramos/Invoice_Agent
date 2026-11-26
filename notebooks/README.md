# notebooks

Notebooks del plan ML-first. Se ejecutan en **Google Colab con GPU T4**, en orden, y se versionan **sin
salidas** (`outputs: []`, `execution_count: null`). El código reutilizable vive en `src/invoice_agent/`; los
notebooks lo importan desde un zip del repositorio o con `git clone`.

| Notebook | Nodo | Qué hace | Deja (fuera de Git) |
| --- | --- | --- | --- |
| [`01_catmus_es_datos_baseline.ipynb`](01_catmus_es_datos_baseline.ipynb) | N1A/N1B | Descarga verificada de los 2 shards `L<spa>` de DS-04, filtrado, partición reproducible y baseline E00 en `test` | `catmus_es_v1.json`, `e00_test.jsonl` |
| [`02_trocr_e01_finetune.ipynb`](02_trocr_e01_finetune.ipynb) | N2A | Fine-tuning E01 con `Seq2SeqTrainer`, E00 frente a E01 pareado, análisis de tildes y publicación privada en HF Hub | Checkpoint E01 en HF Hub privado, curvas |
| [`03_agente_eval.ipynb`](03_agente_eval.ipynb) | N3B/N4A | Línea: 6 modos (OCR, E00, E01, política, agente LLM, oráculo). Documento: DS-03 con y sin LLM | `n3b_summary.json`, CSV, PNG |
| [`04_demo_gradio.ipynb`](04_demo_gradio.ipynb) | N3B/N5A | Demo interactiva con `share=False`: pestaña de factura o documento y pestaña E00 frente a E01 | — |

Los resultados verificados están en [`evaluation/README.md`](../evaluation/README.md).

## Requisitos de ejecución

- **Secretos (Colab Secrets, nunca en celdas):** `HF_TOKEN` (lectura; escritura en el 02), `HF_HUB_REPO`
  (repo privado de E01) y, para el LLM, `FOUNDRY_ENDPOINT`, `FOUNDRY_API_KEY`, `FOUNDRY_DEPLOYMENT`
  (`gpt-5-mini`) y, opcionalmente, `FOUNDRY_API_VERSION`.
- **Código del repo** (notebooks 03 y 04): sube a `/content` un zip generado desde `main`. Créalo fuera del
  repositorio para no versionarlo:

  ```powershell
  git archive --format=zip -o ..\invoice_agent_src.zip HEAD src data/schemas
  ```

- **Partición:** el 01 la genera, y el 02 y el 03 leen
  [`evaluation/splits/catmus_es_v1.json`](../evaluation/splits/catmus_es_v1.json) (SHA-256 `62cd0d2d…5900931`) y
  verifican cada fila por hash. Si el archivo no está en el runtime, lo piden con `files.upload()`.
- **Revisiones fijadas:** DS-04 `a23ea513…`, DS-03 `446bab08…`, E00 por SHA resuelto en el Hub, y E01 en
  `E01_REVISION`. Siempre con `trust_remote_code=False`.

## Correcciones técnicas registradas (N5B)

- **02, `transformers` 5.x (probado con 5.22.1).** `decoder_start_token_id`, `pad_token_id` y `eos_token_id`
  ya no están garantizados en `model.config`. Ahora se leen de `model.generation_config`, con respaldo en
  `model.config` y `model.config.decoder` (y el tokenizer como último recurso), y se fijan en los tres
  sitios.
- **04, proxy de Colab.** El puerto se fija antes de lanzar y se pasa `root_path` con la URL del proxy
  privado de Colab (`google.colab.kernel.proxyPort`), para que las imágenes con cajas carguen dentro del
  iframe. Se mantienen `share=False` y `server_name="127.0.0.1"`, y se aborta si algún motor TrOCR no usa
  `trust_remote_code=False`.

## Reglas

- Limpia todas las salidas antes de hacer commit (Editar > Borrar todas las salidas). Ninguna celda debe
  quedar con `execution_count`.
- No incluyas datos, imágenes de documentos, claves, tokens ni URL firmadas en celdas ni en salidas. Las
  imágenes y PDF de esta carpeta están excluidos por [`.gitignore`](../.gitignore).
- No subas facturas reales ni documentos con datos personales a la demo.
