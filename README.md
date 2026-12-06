# Invoice Agent — Extracción Contable Híbrida (OCR + TrOCR + VLM)

Agente inteligente para procesar **facturas impresas y manuscritas en español** (`PE`, `CO`, `ES`, `MX`, `AR`), combinando **OCR impreso rápido (`RapidOCR`)**, **reconocimiento de escritura manuscrita (`TrOCR-E02` fine-tuned)**, **razonamiento multimodal con herramientas (`gpt-5-mini` en Microsoft Foundry)**, **verificación cruzada con reintento focalizado por recorte** y **validación contable estricta (`Decimal` + JSON Schema Draft 2020-12)**, desplegado en **Azure Container Apps** mediante Bicep.

> **En una línea:** en lugar de enviar todo ciegamente a un VLM, una política determinista de umbral decide qué regiones necesitan HTR, `TrOCR-E02` baja el **CER manuscrito sintético de `0.2846` a `0.0033`** sin olvido catastrófico en español real, y la verificación cruzada logra **`0` errores silenciosos** con **`100 %` de precisión al auto-aceptar** en el benchmark comparativo (`n=24`).

> **Demo en vivo:** [https://ca-invoice-agent-web-dev.calmrock-a2652613.northcentralus.azurecontainerapps.io](https://ca-invoice-agent-web-dev.calmrock-a2652613.northcentralus.azurecontainerapps.io) — protegida con **Cloudflare Turnstile** y límite de peticiones por IP en modo solo lectura *(demo académica sin PII; en CPU con `minReplicas: 0`, el arranque inicial o la primera factura toma ~30–50 s)*.

---

## Aspectos destacados

- **Ruteo eficiente línea vs. documento (`18×` más rápido):** la política determinista (`confianza RapidOCR < 0.75` o vacío → `TrOCR`) replica **`60/60`** decisiones del agente LLM a nivel de línea con **`1/18` de latencia** (`734 ms` vs `12,941 ms`), reservando el VLM exclusivamente para estructuración global y resolución de discrepancias visuales.
- **Dataset propio (`5,000` facturas / `214,152` recortes) + Fine-Tuning continuado (`TrOCR-E02`):** entrenado desde `E01` con `6,000` recortes degradados de `Diffusion v1` + `3,800` líneas de *replay* de `CATMuS-es`; bajó el CER en dominio de facturas de **`0.2846 → 0.0033`** (`988/1,000` líneas exactas) manteniendo e incluso mejorando el español real (`CATMuS-es test`: `0.1167 → 0.1113`).
- **Cero errores silenciosos en benchmark comparativo (`n=24`):** frente a un pipeline VLM alternativo sin HTR (`gemini-3.1-flash-lite`), nuestro agente (`vision + crosscheck + reintento por recorte`) logró **`58.3 %` (`14/24`)** estricto en los 3 campos clave (`91.7 %` en `total`, `95.8 %` en `subtotal`, `100 %` en `tax`), **`0` errores silenciosos** y **`100 %` (`4/4`) precisión de auto-aceptación** (vs. `0/24` estricto y `1` error silencioso del baseline alternativo).
- **Ingeniería lista para producción:** **`708` tests unitarios 100 % offline**, análisis estático y de seguridad con `ruff` (reglas `S`), puerta anti-bot con **Cloudflare Turnstile** + *rate limit* por IP (`turnstile.py`), caché LRU limitada a **2 modelos `TrOCR` en RAM** (evita OOM en contenedores CPU de `8 GiB`), control preventivo de nitidez por Laplaciana 3×3 (sin OpenCV) y plataforma Azure declarativa en **Bicep** sin claves compartidas ni SAS.

---

## 1. Arquitectura del Sistema y Despliegue en Azure

![Arquitectura en la nube de Invoice Agent](docs/assets/arquitectura_nube_invoice_agent.png)

### Flujo de decisión del agente (`Percepción → Ruteo → Razonamiento → Verificación`)

```mermaid
flowchart LR
    U["Visitante verificado (Cloudflare Turnstile + Rate Limit)"] --> Q["Filtro preventivo de nitidez (Laplaciana 3x3 sin OpenCV)"]
    Q --> OCR["RapidOCR (texto impreso + bounding boxes)"]
    OCR --> P{"Confianza < 0.75 o vacio?"}
    P -- "No" --> AG["InvoiceAgent (Foundry gpt-5-mini + vision=True)"]
    P -- "Si" --> HTR["TrOCR-E02 / E01 (cache LRU max 2 en RAM)"]
    HTR --> AG
    AG --> V["Validacion JSON Schema + Decimal + Perfil PE / AR / GEN"]
    V --> XC["Verificacion cruzada (crosscheck.py: OCR/HTR vs LLM)"]
    XC -- "Sin respaldo y crop_retries = 1" --> CR["Recorte ampliado bbox + 1 reintento focalizado"]
    CR --> V
    XC -- "Respaldado" --> OK["Auto-aceptacion (needs_review = false)"]
    XC -- "Sin respaldo tras reintento" --> REV["Revision humana en UI -> Azure Blob annotations/"]
```

### Decisiones clave de diseño

1. **Verificación cruzada + reintento focalizado por recorte (`crosscheck.py`, `crop.py`, `agent.py`):**
   - Contrastar `invoice_number`, `issue_date` y `total` contra las lecturas locales OCR/HTR evita alucinaciones numéricas del VLM.
   - Incluye normalización contextual conservadora (`S→5`, `O→0`, `I/L→1` solo en importes numéricos, sin alterar códigos como `SOLES`/`S001`), fechas con años de 2 dígitos (`15-5-26`) y prefijos `N.º`/`Nro.`.
   - Si un campo clave queda sin respaldo, el agente recorta la región correspondiente con margen y dispara **máximo 1 reintento visual focalizado (`max_crop_retries=1`)**, aceptando la corrección solo si coincide con evidencia local; de lo contrario fuerza `needs_review = true`.
2. **Validación contable y perfiles fiscales (`validate.py`):**
   - Toda la aritmética (`subtotal + tax ≈ total`, suma de ítems) corre en `Decimal` exacto (tolerancia `0.02`, rechazo de `NaN`/`Infinity`).
   - Perfiles fiscales seleccionables: `GEN` (por defecto), `PE` (RUC de 11 dígitos con prefijos `10`/`15`/`17`/`20`, verificación módulo 11 SUNAT y monedas `PEN`/`USD`) y `AR` (CUIT y monedas `ARS`/`USD`).
3. **Gestión de memoria e infraestructura segura (`infra/bicep/`, `web/`):**
   - **Prevención de OOM en CPU:** `EngineRegistry` carga motores bajo demanda (*lazy*), con bloqueo por hilo (`threading.Lock`) y límite LRU de **máximo 2 modelos `TrOCR` residentes** en RAM (protegiendo `E02` por defecto) dentro de contenedores de `4.0 vCPU / 8.0 GiB` con `minReplicas: 0` (costo `$0` en reposo).
   - **Zero-Secrets & Zero-Shared-Key:** identidad administrada `UserAssigned` (`id-invoice-agent-web-dev`) con privilegio mínimo (`AcrPull` sobre ACR + `Storage Blob Data Contributor` **únicamente** en el contenedor `annotations/`), Storage Account con firewall `defaultAction: Deny` conectado por **Service Endpoint `Microsoft.Storage`**, `allowSharedKeyAccess: false`, `allowBlobPublicAccess: false`; y en la demo web pública, puerta **Cloudflare Turnstile** (*siteverify* HMAC-SHA256 *fail-closed*, middleware ASGI puro compatible con SSE de Gradio) + límite por IP + escritura a Blob desactivada (con **Entra ID Easy Auth** listo para despliegues internos).
   - **Anti-tampering:** siempre `trust_remote_code=False`, `share=False` y sanitización de errores en clientes LLM para no filtrar credenciales en trazas.

---

## 2. Resultados Experimentales y Rigor Metodológico

Todos los experimentos cuentan con particiones reproducibles por SHA-256 (`evaluation/splits/`) e intervalos de confianza al 95 % por *bootstrap* de `1,000` réplicas.

| # | Experimento | Muestra / Split | Métrica principal | Resultado clave |
| --- | --- | --- | --- | --- |
| **1** | **Transferencia HTR al español (`E00 → E01`)** | `CATMuS/modern L<spa> test` (`n=316`, `num_beams=4`) | CER / WER | CER **`0.7125 → 0.1160`** (`Δ −0.5964`, IC `[−0.6125, −0.5793]`); WER `1.0882 → 0.3248`; soporte parcial de tildes y `ñ` (`10/14`). |
| **2** | **Política de ruteo a nivel de línea (`umbral 0.75`)** | Mixto real `hw` + impreso (`n=60` y `n=632`) | CER y latencia | `Agente LLM − Política = 0.0000` (`60/60` idénticas, `CER 0.0683`), pero **`18×` más rápida** (`734 ms` vs `12,941 ms`). Frente a `RapidOCR` solo (`0.5429`): `Δ −0.4696`. |
| **3** | **Extracción documental (`DS-03`) + Visión/Cross-check** | `DS-03 dev` (`n=20`, `8` manuscritas; y `20×3`) | Exactitud 3 campos clave y fallos | Micro-fix `M3` (`n=20`): `invoice_number` `5%→90%`, `issue_date` `0%→85%`, `total` `0%→95%`. Al sumar `vision + xcheck` (`20×3`): exactitud global **`81.7% → 88.3%`** y errores silenciosos **`8 → 4`**. |
| **4** | **Fine-Tuning continuado (`TrOCR-E02` + replay)** | `Diffusion v1 test` (`n=1,000` degradados, `6` escritores no vistos) + control `CATMuS-es` (`n=316`) | CER sin olvido y CER dominio | En facturas sintéticas: `E00` `0.2556`, `E01` `0.2846` → **`E02` `0.0033`** (`988/1,000` exactas; `0.0005` en `567` textos inéditos). Control `CATMuS-es`: **`0.1167 → 0.1113`** (`Δ −0.0054`). |
| **5** | **End-to-End facturas completas (`E01` vs `E02` sin VLM)** | `Diffusion v1 test shard-09` (`n=30`, `5 × 6` escritores) | `all_3_exact` | Cambiar solo `E01 → E02` elevó `all_3_exact` de **`13.3 % (4/30) → 43.3 % (13/30)`** (`+30.0 pp`, IC `[+10.0, +50.0]`), con **`+62.5 pp` en `photo`** (`1/8 → 6/8`). |
| **6** | **Benchmark Head-to-Head (`InvoiceAgent` vs VLM alternativo)** | `Diffusion v1 test shard-09` (`n=24` estratificadas, CPU-only) | Exactitud estricta, errores silenciosos y costo | **`InvoiceAgent`** (`vision+xcheck+crop+E01`): **`58.3 % (14/24)`** estricto (`65.0 %` rot `0°`, `total 91.7 %`, `subtotal 95.8 %`, `tax 100 %`), **`0` errores silenciosos**, **`100 %` (`4/4`) precisión de auto-aceptación**, `50.6 s/doc`, `2.04 GB` RAM. Baseline (`gemini-3.1-flash-lite` sin HTR): `0/24` estricto (`14/24` leniente por formato no-ISO), `1` error silencioso, `20.2 s/doc`, `284 MB` RAM. |

### Limitaciones honestas y brechas conocidas

1. **Validez externa de `TrOCR-E02` (`CER 0.0033`):** mide desempeño dentro de la distribución de `Diffusion v1` (`~70` palabras de vocabulario ASCII sin tildes ni `ñ`, con dígitos provenientes de un banco finito por escritor/split); no garantiza el mismo CER sobre fotos reales de campo con escritura libre.
2. **Fuga de documento en `CATMuS-es` (`leakage_risk: high`):** el subconjunto español disponible en `CATMuS/modern` proviene de un único manuscrito histórico del siglo XIX (`nobs_Araucania`, Chile, 1850–1881), por lo que el CER absoluto (`0.1113`) refleja adaptación a esa mano (aunque `Δ −0.596` respecto a `E00` confirma aprendizaje real de español manuscrito).
3. **Degradaciones `fax` y rotación `90°/270°`:** el benchmark de 24 facturas aisló que la caída restante se concentra en `fax` (`1/6` en `key3`) y páginas rotadas (`1/4` vs `13/20` sin rotación). Incorporar un detector automático de orientación previo a `ocr_document()` es la mejora directa de mayor retorno.
4. **Evaluación conjunta pendiente:** el Experimento 5 (`30` facturas) corrió antes de fusionar `vision + crosscheck + crop`, y el Experimento 6 (`24` facturas) corrió con `E01` en vez de `E02`; queda pendiente correr `TrOCR-E02 + vision + crosscheck + max_crop_retries=1` sobre todo `shard-09` y completar el split `test` (`137` facturas) de `DS-03`.

---

## 3. Modelos y Datasets en Hugging Face

Todas las fuentes están fijadas por commit SHA-1 exacto en [`src/invoice_agent/web/config.py`](src/invoice_agent/web/config.py) y [`data/catalog/datasets.yaml`](data/catalog/datasets.yaml).

### Modelos HTR (`TrOCR`)

| Modelo | Base | Repositorio Hugging Face | Revisión fijada (SHA) | Uso / Licencia |
| --- | --- | --- | --- | --- |
| **`TrOCR-E00`** | Base oficial | [`microsoft/trocr-base-handwritten`](https://huggingface.co/microsoft/trocr-base-handwritten) | `eaacaf452b06...` | Baseline cero-shot en español (Público / MIT) |
| **`TrOCR-E01`** | `E00` + `CATMuS-es` | [`prxhh/invoice-agent-trocr-catmus-es`](https://huggingface.co/prxhh/invoice-agent-trocr-catmus-es) | `0f2679ecf7ab2322d4561b4d5f0798ebeecac91f` | Manuscrito español histórico; replay para `E02` (CC BY 4.0) |
| **`TrOCR-E02`** | `E01` + `Diffusion v1` | [`prxhh/invoice-agent-trocr-e02-invoices-es`](https://huggingface.co/prxhh/invoice-agent-trocr-e02-invoices-es) | `b41fe56d01558c5d4c087d76dce76c5e902dd9d4` | Modelo activo por defecto en la web app; **acceso académico no comercial** (derivado de IAM/DiffusionPen) |

### Datasets (propio y externos)

| ID | Dataset | Fuente / Repositorio | Revisión fijada (SHA) | Tamaño / Cobertura y Licencia |
| --- | --- | --- | --- | --- |
| **Propio** | **Invoice Agent Diffusion v1** | [`prxhh/invoice-agent-diffusion-v1`](https://huggingface.co/datasets/prxhh/invoice-agent-diffusion-v1) | `41372f5737d9edda4ee48d201c9576d559499adb` | **`5,000` facturas / `214,152` recortes (`2.97 GB`)**. `40` escritores IAM disjuntos (`28 train / 6 val / 6 test`, cero fuga), `4` perfiles de país (`PE`, `CO`, `ES`, `MX`), `4` degradaciones (`clean`, `scan`, `photo`, `fax`). Incluye `reports/crops_index_v1.parquet` marcando `324` recortes excluidos de `w85`. **Acceso académico restringido (no comercial)** |
| **DS-03** | Invoice Extraction Benchmark | [`drew-ipp/invoice-extraction-benchmark`](https://huggingface.co/datasets/drew-ipp/invoice-extraction-benchmark) | `446bab08662790cb39457792243bff5704373b95` | `181` facturas sintéticas (`35.5 MiB` en `raw/`). Partición fija `dev=20 / test=137` en `evaluation/splits/ds03_v1.json` (CC BY 4.0) |
| **DS-04** | CATMuS/modern (`L<spa>`) | [`CATMuS/modern`](https://huggingface.co/datasets/CATMuS/modern) | `a23ea5136db7512c1d9ef08698aac8335c3e3be0` | `3,165` líneas manuscritas útiles (`554 MiB` en `raw/`). Partición `2,533 / 316 / 316` en `evaluation/splits/catmus_es_v1.json` (CC BY 4.0) |
| **DS-06** | OpenHand-Synth | [`to-be/OpenHand-Synth`](https://huggingface.co/datasets/to-be/OpenHand-Synth) | `8b5027ab2dc6cc944e0ce7fe37997ce046121e66` | `68,077` imágenes sintéticas (`8.16 GiB` en `raw/`) reservadas para expansión multilingüe (CC BY 4.0) |
| **DS-02** | Handwritten Receipts | [Roboflow `handwritten-receipts-5dm3c`](https://universe.roboflow.com/shadow-kolqs/handwritten-receipts-5dm3c) | *Bloqueado intencionalmente* | Auditado (`1,096` imágenes COCO en inglés sin transcripciones HTR); excluido del entrenamiento (CC BY 4.0) |

> **Política de privacidad y licencias:** no se versiona ninguna factura real con PII en Git ni en Hugging Face. Tanto `prxhh/invoice-agent-diffusion-v1` como los pesos `TrOCR-E02` se distribuyen bajo acceso controlado (*gated* / solicitud académica) debido a las restricciones no comerciales de IAM-OnDB y DiffusionPen.

---

## 4. Cómo Escalar Esta Arquitectura a Producción

La base actual procesa facturas de forma síncrona por HTTP (`~50 s/doc` en CPU con PyTorch, `minReplicas: 0`). Para pasar de prototipo evaluado a un **servicio empresarial de alto volumen**:

1. **Desacoplar la API de los workers OCR/HTR (colas + KEDA):**
   - Convertir el endpoint de carga en una API ligera (*ingestion webhook* / FastAPI stateless) que deposite el documento en Azure Blob y publique un evento en **Azure Service Bus** o **Azure Storage Queues**.
   - Escalar los *workers* de inferencia de Container Apps de `0` a `N` réplicas mediante reglas **KEDA** por profundidad de cola, permitiendo picos de fin de mes (cierres contables) sin saturar la interfaz web ni pagar capacidad ociosa el resto del mes.
2. **Acelerar HTR e inferencia (`50 s` → `< 3 s/doc`):**
   - Exportar `TrOCR-E02` a **ONNX Runtime** o **TensorRT** (cuantización FP16/INT8) y ejecutar en perfiles **GPU Serverless de Azure Container Apps** o Azure Machine Learning endpoints con *dynamic batching* sobre los recortes manuscritos detectados por `RapidOCR`.
   - Agregar **caché por hash SHA-256 del documento** (y por recorte) antes de invocar Foundry para evitar reprocesar comprobantes duplicados y reducir costo de tokens.
3. **Resolver los cuellos de botella medidos (`fax` y rotación) y cerrar el ciclo de Active Learning:**
   - Añadir un detector ligero de orientación (`0°/90°/180°/270°`) antes de `ocr_document()` (recuperaría la caída observada en documentos rotados: `25 %` vs `65 %`).
   - Incorporar mejora de contraste adaptativa y filtrado específico cuando el detector local identifique degradación tipo `fax`.
   - Automatizar un pipeline mensual desde el contenedor **`annotations/`** (donde hoy la UI guarda las correcciones humanas verificadas): anonimizar PII, consolidar nuevas muestras reales y reentrenar `TrOCR-E03+` combinando datos reales + *replay* para mejorar continuamente sin olvido catastrófico.
4. **Habilitación comercial y reglas fiscales multi-país:**
   - Sustituir el banco sintético derivado de IAM-OnDB/DiffusionPen por escritura humana con consentimiento o generadores sintéticos con licencia comercial antes de ofrecer despliegues B2B.
   - Completar validadores fiscales nativos para `CO`, `MX` y `ES` junto a `PE` y `AR`, además de validación asíncrona contra padrones tributarios oficiales (p. ej. estado de contribuyente SUNAT/RUC) antes de aprobar registros contables automáticamente (`needs_review = false`).
5. **Gobernanza, seguridad y observabilidad en `prod`:**
   - Añadir **CI/CD en GitHub Actions** (`pytest` + `ruff` + `az bicep lint` + escaneo de secretos) y despliegue progresivo por revisiones con división de tráfico (`10 % → 100 %`) en ACA.
   - Endurecer Key Vault con `enablePurgeProtection: true`, añadir **Private Endpoints** para Storage y Key Vault (eliminando tráfico público de administración), e instrumentar **OpenTelemetry + Application Insights** midiendo en producción la tasa de `auto_accept` vs. tasa de corrección humana en `annotations/` (alerta temprana de deriva de modelo).

---

## 5. Ejecución Local, Pruebas e Infraestructura

### Preparación y pruebas locales (`708` tests 100 % offline)

Requisitos: **Python 3.11 o 3.12** (recomendado `3.12`, ver [`.python-version`](.python-version)) y Git.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -e ".[dev]"
Copy-Item .env.example .env
```

Ejecuta la suite completa y las verificaciones de calidad/seguridad (sin red, sin GPU y sin credenciales):

```powershell
ruff check .
ruff format --check .
pytest
```

### Validación y arranque de la aplicación web

```powershell
# Comprobación offline de esquema JSON, dependencias y carga perezosa de motores
python -m invoice_agent.web selfcheck

# Arrancar servidor web local en http://127.0.0.1:7860
python -m invoice_agent.web
```

Para construir la imagen web ligera (`PyTorch CPU-only`, usuario no-root `10001`):

```powershell
docker build -f Dockerfile.web -t <acr>.azurecr.io/invoice-agent-web:<tag> .
```

### Validación de infraestructura Bicep (`infra/bicep/`)

```powershell
az bicep lint --file infra/bicep/main.bicep
az bicep build --file infra/bicep/main.bicep --stdout > $null
az deployment sub what-if --location northcentralus --parameters infra/bicep/environments/dev/main.bicepparam
```

Ver guía completa de despliegue por etapas (`deploymentStage` 1 → 3) y operación del job de ingesta en [`infra/bicep/README.md`](infra/bicep/README.md) y [`docs/architecture/azure-data-platform.md`](docs/architecture/azure-data-platform.md).

---

## 6. Estructura del Repositorio

```text
Invoice_Agent/
├── src/invoice_agent/
│   ├── agent/            Núcleo del agente: OCR/HTR, política 0.75, Foundry LLM, crosscheck, crop retry, validación
│   ├── web/              Aplicación Gradio + FastAPI (/healthz, selfcheck, Turnstile + rate limit, plantillas curadas)
│   ├── evaluation/       Métricas CER/WER (bootstrap IC 95 %) y evaluador reproducible de DS-03
│   └── ingestion/        Pipeline seguro de ingesta de datasets a Azure Blob (Managed Identity + SHA-256)
├── notebooks/            Notebooks reproducibles en Colab (01–04 serie base CATMuS/E01; 06–11 Diffusion v1 y TrOCR-E02)
├── infra/bicep/          IaC modular (VNet Service Endpoint, Storage Deny, Key Vault RBAC, ACR Basic, ACA Job)
├── data/                 Catálogo de fuentes (`datasets.yaml`), esquemas JSON (`invoice.json`) y documentación de pipelines
├── evaluation/           Resultados verificados y particiones fijas (`catmus_es_v1.json`, `ds03_v1.json`)
├── tests/                708 pruebas unitarias e integración offline (agent, evaluation, ingestion, infra, web)
├── docs/                 Arquitectura en la nube, datasets, desarrollo y operaciones
├── Dockerfile            Imagen del job de ingesta (lock con hashes en `requirements/ingestion.lock.txt`)
└── Dockerfile.web        Imagen de la app web CPU-only (FastAPI + Gradio + PyTorch CPU)
```

---

## Licencia y Créditos

- **Código fuente, infraestructura y documentación:** licencia **[MIT](LICENSE)**.
- **Modelos y datasets derivados (`TrOCR-E02`, `prxhh/invoice-agent-diffusion-v1`):** uso estrictamente **académico / no comercial** heredado de IAM-OnDB y DiffusionPen.
- **Autor:** Rony Raul Ramos Arevalo ([GitHub](https://github.com/rony-ramos)).
