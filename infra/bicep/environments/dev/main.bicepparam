// Parametros del entorno dev. Sin secretos ni identificadores personales.
//
// Los valores sensibles (principalId de personas, correos del presupuesto, IPs
// administrativas) NO van aqui. Un archivo .bicepparam no se puede combinar con
// otro: para usarlos, copia este archivo a `main.local.bicepparam` (ignorado por
// Git: /infra/**/*.local.bicepparam), completa alli esos valores y despliega con
// la copia local.
//
// Etapas: 1 = fundacion, 2 = acceso (RBAC), 3 = runtime. Cambiar
// `deploymentStage` entre despliegues (ver infra/bicep/README.md).

using '../../main.bicep'

param location = 'northcentralus'
param environmentName = 'dev'
param resourceGroupName = 'rg-invoice-agent-dev'

// Nombres globalmente unicos con sufijo no predecible. Reconfirmar la
// disponibilidad justo antes de desplegar (az storage account check-name, etc.).
param storageAccountName = 'stinvoiceagentdevtdgb54'
param keyVaultName = 'kv-invagent-dev-tdgb54'
param registryName = 'acrinvoiceagentdevtdgb54'

// --- Etapa de despliegue --------------------------------------------------
param deploymentStage = 1

// --- Red (Opcion A) -------------------------------------------------------
param vnetAddressPrefix = '10.40.0.0/16'
// /24: el minimo admitido es /27, pero Container Apps no permite redimensionar la
// subnet de un entorno ya creado; el espacio adicional no tiene costo.
param acaSubnetPrefix = '10.40.0.0/24'

// --- Storage --------------------------------------------------------------
// IPs administrativas temporales: dejar vacio y anadir solo en main.local.
param allowedAdminIps = []
param blobSoftDeleteDays = 14
param containerSoftDeleteDays = 14
// Activar (true) solo tras validar la primera ingesta. Las politicas quedan
// DESBLOQUEADAS; bloquearlas es una decision manual e irreversible.
param enableContainerImmutability = false
param immutabilityRetentionDays = 30

// --- Key Vault ------------------------------------------------------------
param keyVaultSoftDeleteDays = 7
param keyVaultPurgeProtection = false
param secretEnvMappings = [
  {
    envName: 'ROBOFLOW_API_KEY'
    secretName: 'roboflow-api-key'
  }
]
// Pasar a true en la etapa 2 SOLO despues de crear los secretos en Key Vault.
param assignSecretRoles = false

// --- Observabilidad y presupuesto ----------------------------------------
param logRetentionDays = 30
param logDailyQuotaGb = '0.1'
// El presupuesto es opcional y requiere correos (en main.local.bicepparam).
param deployBudget = false
param budgetAmount = 50
param budgetStartDate = '2026-12-01'
param budgetContactEmails = []

// --- Runtime (etapa 3) ----------------------------------------------------
param ingestionImageName = 'invoice-agent-ingest'
param ingestionImageTag = '0.2.0'
// Rellenar con el digest real tras publicar la imagen 0.2.0 (fija la imagen inmutable). Mientras
// este vacio, la etapa 3 referenciaria el tag `0.2.0`, que aun no existe en el ACR.
param ingestionImageDigest = ''
param jobCpu = '1.0'
param jobMemory = '2Gi'
param jobTimeoutSeconds = 7200
// 12 GiB (antes 5 GiB): DS-06 pesa ~8,2 GiB segun el listado de Hugging Face (por verificar).
param maxBytesPerDataset = '12884901888'
param maxFileBytes = '1073741824'
param maxImagePixels = '100000000'
param allowedDownloadDomains = 'huggingface.co,*.huggingface.co,*.hf.co,api.roboflow.com,app.roboflow.com,storage.googleapis.com'
