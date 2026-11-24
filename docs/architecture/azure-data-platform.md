# Plataforma de datos en Azure (dev)

**Estado: desplegada en `dev` (etapas 1 a 3 en `rg-invoice-agent-dev`, `northcentralus`), con la imagen de ingesta
`0.3.0` publicada en el ACR y el Container Apps Job ejecutado en modo `selfcheck`, `plan` e `ingest`.** Los resultados
de la ingesta de cada dataset (cantidades, hashes y rutas sin SAS) están en
[`data/catalog/datasets.yaml`](../../data/catalog/datasets.yaml). Siguen **pendientes y sin aplicar**: el candado
`CanNotDelete` sobre el Storage, el presupuesto (`deployBudget=false`), la carga de secretos en Key Vault y los roles por
secreto (`assignSecretRoles=false`; DS-02 queda bloqueado por eso). `rg-ronyramos2026-1438` no forma parte de esta
plataforma y no se modifica.

Implementación: [`infra/bicep`](../../infra/bicep/README.md) · Pipeline: [`data/pipelines`](../../data/pipelines/README.md)
· Código: [`src/invoice_agent/ingestion`](../../src/invoice_agent/ingestion).

## 1. Decisiones aprobadas

| Tema                | Decisión                                                                                           |
| ------------------- | -------------------------------------------------------------------------------------------------- |
| Región / suscripción | `northcentralus`; suscripción FreeTrial con límite de gasto                                        |
| Resource Group      | `rg-invoice-agent-dev` (se crea en la etapa 1 del despliegue)                                      |
| Almacenamiento      | Storage Account con 5 contenedores: `raw`, `curated`, `annotations`, `benchmark`, `artifacts`      |
| Runtime             | **Azure Container Apps Job** (manual, 1 réplica, sin reintentos, con timeout)                      |
| Imágenes            | Azure Container Registry **Basic**, descarga con Managed Identity (`AcrPull`)                      |
| Secretos            | Key Vault Standard con RBAC; dev: borrado lógico 7 días, sin protección contra purga               |
| Observabilidad      | Log Analytics con tope diario de ingesta                                                           |
| Red (opción A)      | VNet gratuita (`10.40.0.0/16`) + **Service Endpoint `Microsoft.Storage`** en una subnet `/24` delegada a `Microsoft.App/environments` (costo USD 0; `/27` es el mínimo, pero Container Apps no permite redimensionarla después) |
| Excluido            | Microsoft Foundry dedicado y Azure Machine Learning (no hay módulos ni recursos en esta fase)      |

Prohibido por diseño: depender de `ipRules` con la IP pública de salida de Container Apps (no es estable ni exclusiva).

## 2. Vista general

```text
  Internet (solo dominios de la allowlist, TLS verificado)
        │  huggingface.co · *.hf.co · api.roboflow.com · …
        ▼
 ┌──────────────────────── rg-invoice-agent-dev (northcentralus) ───────────────────────┐
 │  Container Apps Job ──(Managed Identity)──► Storage Account (firewall: Deny)          │
 │   subnet delegada  ─── Service Endpoint ──►   raw · curated · annotations · artifacts  │
 │   (VNet 10.40.0.0/16)                         benchmark (solo lectura para la ingesta) │
 │        │  ▲                                                                            │
 │        │  └── secretos como referencias ── Key Vault (RBAC)                            │
 │        └── imagen privada ─────────────────── ACR Basic (AcrPull)                      │
 │  Log Analytics ◄── logs del job y escrituras/borrados de blobs (diagnóstico)           │
 └────────────────────────────────────────────────────────────────────────────────────────┘
```

## 3. Contenedores de datos

| Contenedor    | Contenido                                                          | Escribe la ingesta | Retención por tiempo |
| ------------- | ------------------------------------------------------------------ | ------------------ | -------------------- |
| `raw`         | Originales descargados (inmutables) y manifiestos de procedencia   | Sí                 | Opcional (desbloqueada) |
| `curated`     | Derivados: contenido extraído de ZIP y particiones train/val/test  | Sí                 | No                   |
| `annotations` | Índices derivados (p. ej. filtro de español); anotaciones revisadas | Sí                | No                   |
| `benchmark`   | Conjuntos de evaluación protegidos                                 | **No**             | Opcional (desbloqueada) |
| `artifacts`   | Planes, manifiestos parciales y otros informes de ejecución        | Sí                 | No                   |

## 4. Identidades y permisos

| Identidad / rol                                  | Ámbito                                                       | Motivo                                  |
| ------------------------------------------------ | ------------------------------------------------------------ | --------------------------------------- |
| MI de ingesta · Storage Blob Data Contributor    | `raw`, `curated`, `annotations`, `artifacts` (por contenedor) | Escribir sin acceso a `benchmark`       |
| MI de ingesta · AcrPull                          | Registro ACR                                                 | Descargar la imagen del job             |
| MI de ingesta · Key Vault Secrets User           | Solo los secretos necesarios (por secreto)                   | Leer `roboflow-api-key` (y `HF_TOKEN` si hiciera falta) |
| Personas · Reader/Contributor (opcional)         | Contenedores concretos (`dataRoleAssignments`)               | Revisión de datos; identificadores en archivos locales |
| Quien administra secretos · Key Vault Secrets Officer | Key Vault (asignación manual, requiere aprobación)      | Cargar secretos desde el portal o archivo |

La MI de usuario se crea **antes** del job para que los roles existan cuando se descargue la imagen y se resuelvan los secretos.

## 5. Controles de seguridad

- **Storage**: sin clave compartida, SAS ni cadena de conexión (`allowSharedKeyAccess: false`); sin acceso público; TLS 1.2 mínimo;
  firewall en `Deny` con excepción para servicios de confianza y la subnet (Service Endpoint); contenedores `publicAccess: None`;
  borrado lógico y diagnóstico de escrituras/borrados a Log Analytics.
- **Originales inmutables**: la ingesta nunca sobrescribe (`If-None-Match: *`); las políticas de retención por tiempo se crean
  *desbloqueadas* (el bloqueo, irreversible, es una decisión manual posterior).
- **Pipeline** (ver su README): `trust_remote_code=False`; solo Managed Identity; claves/SAS en el entorno provocan el fallo de arranque;
  allowlist de dominios revalidada en cada redirección; TLS con verificación; token solo por cabecera y solo a hosts aprobados;
  protección contra Zip Slip, rutas relativas, enlaces simbólicos, bombas de descompresión e imágenes con demasiados píxeles;
  SHA-256 y límites verificados **antes** de confirmar el blob; sin escritura en disco local; metadatos y README tratados como
  datos no confiables; el código del repositorio fuente (`.py`, `.sh`, …) no se ingiere ni se ejecuta.
- **Sin invención de datos**: licencias, idiomas, tamaños, transcripciones y anotaciones permanecen `pending_verification`
  hasta que una persona los verifique; el idioma detectado es heurístico y se rotula `heuristic_unverified`.
- **Dependencias**: instalación solo desde un *lock* con hashes (`requirements/ingestion.lock.txt`).

## 6. Despliegue por etapas

Ver [infra/bicep/README.md](../../infra/bicep/README.md). Resumen: etapa 1 fundación → carga manual de secretos y
publicación de imagen → etapa 2 roles → etapa 3 runtime → primera ejecución en modo `plan`.

## 7. Costos

Orientativos y sin verificar (ver la tabla de [infra/bicep/README.md](../../infra/bicep/README.md#costos-orientativos)). Los únicos
costos fijos previstos son ACR Basic y el almacenamiento; el cómputo solo se factura mientras el job corre y está acotado por
`jobTimeoutSeconds`. El tope diario de Log Analytics y el presupuesto opcional limitan desviaciones.

## 8. Supuestos y desviaciones a revisar

1. **Aprobación**: el diseño se tomó como aprobado al recibir las decisiones detalladas del Prompt 03; no hubo una respuesta explícita
   de "aprobado" al borrador previo. Se debe confirmar antes de desplegar.
2. **Key Vault** con red pública y `defaultAction: Allow` (autorización solo por RBAC): las referencias de secretos de Container Apps
   se resuelven por identidad. Endurecerlo con Service Endpoint de Key Vault queda como mejora fuera del alcance aprobado.
3. **Protección contra purga**: ARM rechaza `enablePurgeProtection: false`; la propiedad se omite cuando el parámetro es `false`.
4. **ACR Basic**: no declara `anonymousPullEnabled`; en SKU Basic el pull anónimo está deshabilitado por diseño y no es configurable (la
   propiedad solo existe en Standard/Premium). Una prueba estática exige SKU `Basic`, `adminUserEnabled: false` y que no se declare esa propiedad.
5. **API de Roboflow**: el contrato (autenticación por cabecera y `export.link`) **no está verificado**. Como está prohibido pasar secretos en
   la URL, si la API exigiera `api_key` en la query se requiere una excepción aprobada; hasta entonces la ingesta de DS-02 falla de forma segura.
6. **Hugging Face**: se usa solo la API HTTP del Hub (sin la librería `datasets`); los tamaños y hashes provienen del listado (`lfs`) y deben
   confirmarse en la primera ejecución `plan`. DS-03 podría incluir archivos `.py` (dato reportado por el equipo): se omiten.
7. **Dominios de descarga**: `app.roboflow.com` y `storage.googleapis.com` son una lista inicial a confirmar con `plan`.
8. **Entorno local**: Python 3.12 (fijado en `.python-version` y en la imagen) no está instalado en el equipo; las pruebas unitarias corren con 3.13.
   El *lock* se generó en Windows con 3.13, pero se verificó con `docker build` sobre `python:3.12-slim-bookworm` (Linux): `pip install --require-hashes
   --no-deps` instala sin fallos de hashes ni marcadores, y `selfcheck` corre en contenedor con el usuario no-root `10001`. La imagen base está fijada por
   digest en el `Dockerfile`; refrescarlo periódicamente para recibir parches de seguridad.
9. **Límites iniciales** (12 GiB por dataset, 1 GiB por archivo, 100 M píxeles): conservadores; los tamaños reales siguen pendientes.
   El tope por dataset subió de 5 a 12 GiB porque DS-06 pesa ~8,2 GiB según el listado de Hugging Face (dato por verificar con `plan`).
   DS-04 se acota con `source.include_patterns` (solo los shards `L<spa>` y la ficha) en lugar de descargar todo el repositorio.
10. **Providers sin registrar**: `Microsoft.KeyVault`, `Microsoft.Network`, `Microsoft.ContainerRegistry`, `Microsoft.OperationalInsights`,
    `Microsoft.Insights` y `Microsoft.App`. Registrarlos es parte del Prompt 04.
