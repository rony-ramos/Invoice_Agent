# infra/bicep

Plantillas [Bicep](https://learn.microsoft.com/azure/azure-resource-manager/bicep/)
de la plataforma de datos de Invoice Agent en Azure.

> **Estado: desplegado en `dev` (etapas 1 a 3 en `rg-invoice-agent-dev`).** Las
> plantillas compilan, pasan el linter y su *what-if* (solo lectura) es correcto.
> Sin aplicar y con aprobación explícita pendiente: el candado `CanNotDelete`,
> el presupuesto (`deployBudget`) y los secretos con sus roles
> (`assignSecretRoles`). Los comandos de abajo son la referencia del despliegue ya realizado.
> Diseño y decisiones: [docs/architecture/azure-data-platform.md](../../docs/architecture/azure-data-platform.md).

## Estructura

| Ruta                                   | Contenido                                                                       |
| -------------------------------------- | ------------------------------------------------------------------------------- |
| `main.bicep`                           | Orquestador a **alcance de suscripción**: crea el Resource Group y los módulos  |
| `bicepconfig.json`                     | Reglas del linter (errores en secretos, URLs fijas y parámetros sin usar)       |
| `environments/dev/main.bicepparam`     | Parámetros de `dev` (sin secretos ni datos personales)                          |
| `modules/network.bicep`                | VNet y subnet delegada a `Microsoft.App/environments` con Service Endpoint      |
| `modules/monitoring.bicep`             | Log Analytics con tope diario de ingesta                                        |
| `modules/identity.bicep`               | Managed Identity de usuario para la ingesta                                     |
| `modules/registry.bicep`               | Azure Container Registry **Basic**                                              |
| `modules/keyvault.bicep`               | Key Vault Standard con RBAC                                                     |
| `modules/storage.bicep`                | Storage Account, 5 contenedores, retención y diagnóstico                        |
| `modules/rbac-data.bicep`              | Roles de datos por contenedor                                                   |
| `modules/rbac-runtime.bicep`           | `AcrPull` y `Key Vault Secrets User` (por secreto)                              |
| `modules/container-apps.bicep`         | Entorno Container Apps y **Container Apps Job** de ingesta                      |
| `modules/budget.bicep`                 | Presupuesto mensual (opcional)                                                  |

Quedan **fuera** de esta fase (no hay módulos): Microsoft Foundry dedicado y Azure Machine Learning.

## Etapas de despliegue

El parámetro acumulativo `deploymentStage` evita desplegar recursos que dependen de pasos manuales.

| Etapa | Qué crea                                                                          | Requisito previo                                                    |
| ----- | --------------------------------------------------------------------------------- | ------------------------------------------------------------------- |
| 1     | Resource Group, red, Log Analytics, identidad, ACR, Key Vault, Storage (+5 contenedores) | Resource Providers registrados (ver más abajo)                      |
| 2     | Roles: datos por contenedor, `AcrPull` y, si `assignSecretRoles=true`, roles por secreto | Etapa 1; los **secretos creados en Key Vault** antes de activar `assignSecretRoles` |
| 3     | Entorno Container Apps y Job de ingesta                                           | Etapa 2; **imagen publicada** en el ACR y secretos existentes       |

*What-if* de referencia (solo creaciones, sin modificar nada): etapa 1 → 15 recursos; etapa 2 → +5 asignaciones
(4 contenedores + `AcrPull`); etapa 3 → +3 (entorno, job y diagnóstico del entorno).

**Validar la etapa 3 antes de cargar `roboflow-api-key`**: si solo se quiere probar el job con los datasets públicos de
Hugging Face (DS-03, DS-04, DS-06), define `param secretEnvMappings = []` en `main.local.bicepparam`. Así el job no declara
referencias a secretos de Key Vault (que fallarían si el secreto aún no existe) y no se crean roles por secreto. DS-02
(Roboflow) no podrá ejecutarse hasta crear el secreto y restaurar el mapeo `ROBOFLOW_API_KEY ← roboflow-api-key`.

## Parámetros

| Parámetro                          | Valor `dev`                            | Descripción                                                              |
| ---------------------------------- | -------------------------------------- | ------------------------------------------------------------------------ |
| `location`                         | `northcentralus`                       | Región aprobada                                                          |
| `environmentName` / `resourceGroupName` | `dev` / `rg-invoice-agent-dev`    | Entorno y Resource Group                                                 |
| `deploymentStage`                  | `1`                                    | Etapa acumulativa (1, 2 o 3)                                             |
| `storageAccountName`, `keyVaultName`, `registryName` | ver `main.bicepparam` | Nombres globalmente únicos con sufijo no predecible; **reconfirmar disponibilidad antes de desplegar** |
| `vnetAddressPrefix` / `acaSubnetPrefix` | `10.40.0.0/16` / `10.40.0.0/24`   | Red. La subnet es `/24`: el mínimo admitido es `/27`, pero Container Apps no permite redimensionar la subnet de un entorno existente; el espacio extra no tiene costo |
| `allowedAdminIps`                  | `[]`                                   | IPs administrativas temporales en el firewall de Storage; usar `main.local.bicepparam` |
| `blobSoftDeleteDays` / `containerSoftDeleteDays` | `14` / `14`              | Borrado lógico                                                           |
| `enableContainerImmutability` / `immutabilityRetentionDays` | `false` / `30` | Políticas de retención **desbloqueadas** en `raw` y `benchmark`           |
| `keyVaultSoftDeleteDays` / `keyVaultPurgeProtection` | `7` / `false`        | Key Vault dev; en producción activar la protección contra purga          |
| `secretEnvMappings`                | `ROBOFLOW_API_KEY ← roboflow-api-key`  | Secretos de Key Vault expuestos al job como variables de entorno         |
| `assignSecretRoles`                | `false`                                | Crear roles por secreto; activar solo cuando los secretos existen        |
| `logRetentionDays` / `logDailyQuotaGb` | `30` / `'0.1'`                     | Retención y tope diario de ingesta (cadena decimal)                      |
| `deployBudget` / `budgetAmount` / `budgetStartDate` / `budgetContactEmails` | `false` / `50` / `2026-12-01` / `[]` | Presupuesto opcional; correos solo en `*.local.bicepparam`; la fecha debe ser el primer día de un mes |
| `dataRoleAssignments`              | `[]`                                   | Roles de datos para personas/grupos (`principalId` en `*.local.bicepparam`) |
| `ingestionImageName` / `ingestionImageTag` / `ingestionImageDigest` | `invoice-agent-ingest` / `0.3.0` / vacío | Imagen del job; fijar el **digest** tras publicarla (en `main.local.bicepparam`) |
| `jobCpu` / `jobMemory` / `jobTimeoutSeconds` | `'1.0'` / `2Gi` / `7200`        | Recursos y límite de tiempo del job                                      |
| `maxBytesPerDataset` / `maxFileBytes` / `maxImagePixels` | `12 GiB` / `1 GiB` / `100 M` | Límites del pipeline. El tope por dataset subió de 5 a 12 GiB porque DS-06 pesa ~8,2 GiB según el listado de Hugging Face (por verificar con `plan`); el tope por archivo sigue en 1 GiB |
| `allowedDownloadDomains`           | ver `main.bicepparam`                  | Allowlist de dominios de descarga; **confirmar con la ejecución `plan`** |

Los valores sensibles no se versionan: copia `environments/dev/main.bicepparam` a
`environments/dev/main.local.bicepparam` (ignorado por Git, `/infra/**/*.local.bicepparam`) y complétalos allí.
Un `.bicepparam` no puede combinarse con otro archivo; el despliegue usa la copia local completa.

## Identidades y permisos

| Identidad                          | Rol                                | Ámbito                                      |
| ---------------------------------- | ---------------------------------- | ------------------------------------------- |
| MI de ingesta (`id-invoice-agent-ingest-dev`) | Storage Blob Data Contributor | Contenedores `raw`, `curated`, `annotations`, `artifacts` (**no** `benchmark`) |
| MI de ingesta                      | AcrPull                            | El registro ACR                             |
| MI de ingesta                      | Key Vault Secrets User             | Solo los secretos de `secretEnvMappings`    |
| Personas/grupos                    | Reader o Contributor (opcional)    | Contenedores indicados en `dataRoleAssignments` |

No se asignan `Owner`, `Contributor`, `User Access Administrator` ni roles de claves. El acceso a Storage por clave,
SAS o cadena de conexión está deshabilitado (`allowSharedKeyAccess: false`).

## Validación local (solo lectura)

```powershell
az bicep lint --file infra/bicep/main.bicep
az bicep build --file infra/bicep/main.bicep --stdout > $null
az bicep build-params --file infra/bicep/environments/dev/main.bicepparam --stdout > $null
python -m pytest tests/unit/infra
```

*What-if* (no modifica recursos; el Resource Group aún no existe, por eso se usa alcance de suscripción):

```powershell
az deployment sub what-if --location northcentralus --parameters infra/bicep/environments/dev/main.bicepparam
az deployment sub what-if --location northcentralus --parameters infra/bicep/environments/dev/main.bicepparam --parameters deploymentStage=2
```

Límites del *what-if*: no valida cuotas, disponibilidad de nombres, registro de Resource Providers, existencia de
la imagen ni de los secretos, ni si la región admite perfiles de carga de trabajo. Esos puntos se comprueban en la
fase de despliegue.

## Despliegue (referencia; cada paso requiere aprobación explícita)

1. **Registrar Resource Providers** (hoy aparecen sin registrar: `Microsoft.KeyVault`, `Microsoft.Network`,
   `Microsoft.ContainerRegistry`, `Microsoft.OperationalInsights`, `Microsoft.Insights` y `Microsoft.App`):

   ```powershell
   az provider register --namespace Microsoft.KeyVault --wait
   ```

   Repetir para cada espacio de nombres. Es un cambio de suscripción que requiere aprobación.
2. **Etapa 1**:

   ```powershell
   az deployment sub create --name invoice-agent-dev-s1 --location northcentralus --parameters infra/bicep/environments/dev/main.local.bicepparam
   ```

3. **Secretos** (nunca por argumentos de la CLI): la persona administradora necesita primero el rol
   *Key Vault Secrets Officer* sobre el vault (cambio de IAM, requiere aprobación). Crear `roboflow-api-key` desde el
   portal de Azure, o con `az keyvault secret set --vault-name <kv> --name roboflow-api-key --file <archivo>` usando un
   archivo temporal protegido que se elimina de forma segura al terminar. **No** usar `--value`. `HF_TOKEN` solo se
   crea si los datasets lo requieren (los de este catálogo son públicos hasta que se verifique lo contrario).
4. **Imagen** (el job no arranca sin ella):

   ```powershell
   az acr build --registry <acr> --image invoice-agent-ingest:0.3.0 .
   ```

   Si *ACR Tasks* está restringido en la suscripción FreeTrial, usar el método local (requiere Docker en ejecución).
   La imagen base ya viene fijada por digest en el `Dockerfile` (`python:3.12-slim-bookworm`); `--build-arg BASE_IMAGE=...`
   solo hace falta para sustituirla al actualizar parches de seguridad:

   ```powershell
   docker build -t <acr>.azurecr.io/invoice-agent-ingest:0.3.0 .
   az acr login --name <acr>
   docker push <acr>.azurecr.io/invoice-agent-ingest:0.3.0
   ```

   Anota el digest resultante en `ingestionImageDigest`.
5. **Etapa 2** (`deploymentStage=2`, y `assignSecretRoles=true` una vez creados los secretos) y **etapa 3**
   (`deploymentStage=3`).
6. **Primera ejecución**: siempre en modo `plan`. Ver [data/pipelines/README.md](../../data/pipelines/README.md).

## Operar el job

La imagen declara `CMD ["selfcheck"]` y el job **no** define `command`, `args` ni `INGEST_MODE`. Por eso **una
ejecución sin argumentos solo valida la configuración** (sin red ni escrituras) y nunca descarga datos. `plan` e `ingest`
se piden de forma explícita con `--args`, y el dataset llega por la variable de entorno `INGEST_DATASET_ID`.

| Qué ejecutar | Cómo | Efecto |
| ------------ | ---- | ------ |
| `selfcheck`  | `az containerapp job start` sin argumentos | Valida imagen (descarga con `AcrPull`), identidad y variables. Sin red |
| `plan`       | `--args plan` + `INGEST_DATASET_ID=<DS-xx>` | Consulta **solo metadatos** y escribe `artifacts/ingestion/<DS>/<run>/plan.json` |
| `ingest`     | `--args ingest` + `INGEST_DATASET_ID=<DS-xx>` | Descarga a Blob. **Exige** `source.revision` (SHA de 40 hex) fijado en el catálogo |

> **No uses `--dataset` dentro de `--args`**: el CLI de `az` lo interpreta como una opción propia
> (`unrecognized arguments`). Por eso el dataset va en `INGEST_DATASET_ID` y `--args` lleva solo la palabra `plan` o `ingest`.

```powershell
$rg  = 'rg-invoice-agent-dev'
$job = 'caj-invoice-agent-ingest-dev'

# 1) selfcheck: lo que corre por defecto (no toca la red ni el Storage)
az containerapp job start -g $rg -n $job

# 2) plan (o ingest) de un dataset. Se repiten las variables actuales del job y se añade INGEST_DATASET_ID.
$cfg  = az containerapp job show -g $rg -n $job --query "properties.template.containers[0]" -o json | ConvertFrom-Json
$vars = @($cfg.env | ForEach-Object { "$($_.name)=$($_.value)" }) + 'INGEST_DATASET_ID=DS-04'
az containerapp job start -g $rg -n $job --container-name $cfg.name --image $cfg.image --args plan --env-vars @vars

# 3) estado de la ejecución
az containerapp job execution list -g $rg -n $job --query "[].{name:name,status:properties.status}" -o table
```

- **Por qué se repiten las variables:** no se ha verificado si `--env-vars` de `job start` fusiona o reemplaza el entorno del
  contenedor; el procedimiento anterior (las variables existentes más `INGEST_DATASET_ID`) es el que se ejecutó con éxito. Con
  `secretEnvMappings` vacío todas las variables del job tienen valor literal. Si algún día el job lleva secretos
  (`secretEnvMappings` no vacío, p. ej. `ROBOFLOW_API_KEY`), esas variables **no** tienen `value` y el comando de arriba no
  sirve tal cual: verifica primero cómo pasar `NOMBRE=secretref:<secreto>` antes de ejecutar DS-02.
- **Imagen:** `--image $cfg.image` mantiene la referencia por digest ya desplegada (no se cambia la imagen al iniciar).
- **Logs:** el entorno envía los logs por Diagnostic Settings; las tablas son `ContainerAppConsoleLogs`
  y `ContainerAppSystemLogs` (no `*_CL`), con unos minutos de retraso.
- **Resultado de `plan`:** `artifacts/ingestion/<DS>/<run>/plan.json`. El firewall del Storage está en `Deny`; leerlo
  desde un equipo exige una regla de red aprobada (no se añaden IP por defecto).

## Reversión

`az deployment sub create` es **siempre incremental** en ARM: ese comando no tiene `--mode` (el modo `Complete` solo existe a
nivel de Resource Group), por lo que no se usa `--mode Incremental`. Quitar un recurso de la plantilla o bajar `deploymentStage`
**no** lo elimina. Para revertir:

- Eliminar solo lo creado por una etapa (job, entorno, asignaciones de rol) con `az containerapp job delete`,
  `az containerapp env delete` y `az role assignment delete`, tras revisar con `az resource list`.
- Para retirar todo el entorno: `az group delete --name rg-invoice-agent-dev` (**destructivo**; borra datos).
  Los blobs tienen *soft delete* de 14 días y el Key Vault de 7 (con purga permitida en `dev`).
- Las políticas de inmutabilidad **bloqueadas** no se pueden revertir: Bicep nunca las bloquea; hacerlo es una decisión manual.

## Costos orientativos

Valores aproximados para planificar, **sin verificar en esta sesión**; confirmar con la
[calculadora de precios de Azure](https://azure.microsoft.com/pricing/calculator/). La suscripción es FreeTrial con límite de gasto.

| Recurso                      | Impulsor del costo                                                         |
| ---------------------------- | -------------------------------------------------------------------------- |
| ACR Basic                    | Tarifa diaria fija (del orden de unos pocos USD al mes)                    |
| Storage (LRS, Hot)           | GB almacenados y operaciones; los datasets de este catálogo no tienen tamaño verificado |
| Log Analytics                | Acotado por `logDailyQuotaGb` (0,1 GB/día ≈ 3 GB/mes máximo)               |
| Container Apps Job           | Solo mientras corre (vCPU-s y GiB-s); cada ejecución está limitada por `jobTimeoutSeconds` |
| Key Vault Standard           | Por operaciones (centavos al mes con este uso)                             |
| VNet, Service Endpoint, Managed Identity, presupuesto | Sin costo                                                  |

El presupuesto opcional (`deployBudget`) alerta al 50 %, 80 % (real) y 100 % (previsto); es informativo, no detiene recursos.

## Reglas

- Sin secretos en plantillas ni parámetros; identidades administradas y Microsoft Entra ID.
- Parámetros específicos de una persona o máquina: `*.local.bicepparam` (ignorado).
- No desplegar sin revisión previa en Pull Request y aprobación explícita.
