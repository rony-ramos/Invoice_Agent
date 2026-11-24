// Plataforma de datos de Invoice Agent (dev) - ESTADO: DESPLEGADA en dev (etapas 1 a 3).
//
// Alcance (Fase 2, aprobada): VNet + Service Endpoint, Storage (5 contenedores),
// Key Vault, ACR Basic, Log Analytics, Managed Identity, RBAC por contenedor y
// Azure Container Apps Job de ingestion. EXCLUIDOS en esta fase: Foundry
// dedicado y Azure ML Workspace.
//
// Despliegue por etapas controlado con `deploymentStage` (acumulativo):
//   1 = Fundacion : RG, red, observabilidad, identidad, registro, Key Vault, Storage.
//   2 = Acceso    : RBAC de datos, AcrPull y (opcional) roles por secreto.
//   3 = Runtime   : entorno de Container Apps y job de ingestion.
// Cada etapa se redespliega de forma idempotente con el mismo template (sin
// comandos CLI imperativos que generen drift). Ver infra/bicep/README.md.

targetScope = 'subscription'

// ---------------------------------------------------------------------------
// Parametros generales
// ---------------------------------------------------------------------------

@description('Region de Azure aprobada para toda la plataforma.')
param location string = 'northcentralus'

@description('Entorno.')
@allowed([
  'dev'
  'test'
  'prod'
])
param environmentName string = 'dev'

@description('Nombre corto de la carga de trabajo.')
param workloadName string = 'invoice-agent'

@description('Nombre del Resource Group.')
param resourceGroupName string = 'rg-${workloadName}-${environmentName}'

@description('Etiquetas comunes (sin datos personales ni secretos).')
param tags object = {
  workload: workloadName
  environment: environmentName
  managedBy: 'bicep'
}

@description('Etapa de despliegue acumulativa: 1 fundacion, 2 acceso, 3 runtime.')
@allowed([
  1
  2
  3
])
param deploymentStage int = 1

// ---------------------------------------------------------------------------
// Nombres (los globalmente unicos no tienen valor por defecto a proposito)
// ---------------------------------------------------------------------------

@description('Storage Account (3-24, minusculas y numeros, unico global).')
param storageAccountName string

@description('Key Vault (3-24, unico global).')
param keyVaultName string

@description('Azure Container Registry (5-50 alfanumerico, unico global).')
param registryName string

param vnetName string = 'vnet-${workloadName}-${environmentName}'
param acaSubnetName string = 'snet-aca-${environmentName}'
param logAnalyticsName string = 'log-${workloadName}-${environmentName}'
param containerAppsEnvironmentName string = 'cae-${workloadName}-${environmentName}'
param ingestionJobName string = 'caj-${workloadName}-ingest-${environmentName}'
param ingestionIdentityName string = 'id-${workloadName}-ingest-${environmentName}'

// ---------------------------------------------------------------------------
// Red (Opcion A: VNet gratuita + Service Endpoint Microsoft.Storage)
// ---------------------------------------------------------------------------

@description('Espacio de direcciones de la VNet.')
param vnetAddressPrefix string = '10.40.0.0/16'

@description('CIDR de la subnet de Container Apps. /24 por defecto: el minimo admitido es /27, pero Container Apps no permite redimensionar la subnet de un entorno existente; el espacio extra no tiene costo.')
param acaSubnetPrefix string = '10.40.0.0/24'

// ---------------------------------------------------------------------------
// Storage
// ---------------------------------------------------------------------------

@description('IPs administrativas temporales permitidas en el firewall de Storage. Vacio por defecto (la IP local es dinamica).')
param allowedAdminIps array = []

@description('Dias de soft delete de blobs.')
param blobSoftDeleteDays int = 14

@description('Dias de soft delete de contenedores.')
param containerSoftDeleteDays int = 14

@description('Crear politicas de retencion por tiempo DESBLOQUEADAS en raw y benchmark. Activar tras validar la primera ingesta.')
param enableContainerImmutability bool = false

@description('Dias de retencion de las politicas desbloqueadas.')
param immutabilityRetentionDays int = 30

// ---------------------------------------------------------------------------
// Key Vault
// ---------------------------------------------------------------------------

@description('Dias de retencion tras borrado logico del Key Vault (dev: 7).')
param keyVaultSoftDeleteDays int = 7

@description('Proteccion contra purga. dev=false (permite recrear durante el FreeTrial); produccion=true.')
param keyVaultPurgeProtection bool = false

@description('Mapeo de secretos del job: [{ envName, secretName }]. Los valores se cargan manualmente en Key Vault; este template no crea secretos.')
param secretEnvMappings array = [
  {
    envName: 'ROBOFLOW_API_KEY'
    secretName: 'roboflow-api-key'
  }
]

@description('Crear los roles por secreto. Activar solo cuando los secretos ya existen en Key Vault.')
param assignSecretRoles bool = false

// ---------------------------------------------------------------------------
// Observabilidad y presupuesto
// ---------------------------------------------------------------------------

@description('Retencion de logs en dias.')
param logRetentionDays int = 30

@description('Tope diario de ingesta de Log Analytics en GB (cadena decimal).')
param logDailyQuotaGb string = '0.1'

@description('Desplegar el presupuesto (opcional; solo si fue aprobado).')
param deployBudget bool = false

param budgetName string = 'budget-${workloadName}-${environmentName}'

@description('Monto mensual del presupuesto.')
param budgetAmount int = 50

@description('Primer dia de un mes (YYYY-MM-01), actual o futuro.')
param budgetStartDate string = '2026-12-01'

@description('Correos de alerta del presupuesto (datos personales: usar *.local.bicepparam).')
param budgetContactEmails array = []

// ---------------------------------------------------------------------------
// RBAC de personas (opcional)
// ---------------------------------------------------------------------------

@description('Asignaciones de datos por contenedor para personas/grupos: [{ principalId, principalType, role (reader|contributor), containers: [..] }]. Usar *.local.bicepparam; los identificadores no van a Git.')
param dataRoleAssignments array = []

// ---------------------------------------------------------------------------
// Runtime (job de ingestion)
// ---------------------------------------------------------------------------

@description('Nombre de la imagen de ingestion en el ACR.')
param ingestionImageName string = 'invoice-agent-ingest'

@description('Tag de la imagen (se ignora si se indica digest).')
param ingestionImageTag string = '0.3.0'

@description('Digest de la imagen (sha256:...). Recomendado para fijarla de forma inmutable.')
param ingestionImageDigest string = ''

@description('CPU del job (cadena decimal).')
param jobCpu string = '1.0'

@description('Memoria del job.')
param jobMemory string = '2Gi'

@description('Timeout de la replica en segundos.')
param jobTimeoutSeconds int = 7200

@description('Maximo de bytes por dataset (cadena numerica). 12 GiB: DS-06 (~8,2 GiB segun el listado de Hugging Face, por verificar en `plan`) no cabia en 5 GiB. Los tamanos reales siguen pendientes de verificar.')
param maxBytesPerDataset string = '12884901888'

@description('Maximo de bytes por archivo (cadena numerica).')
param maxFileBytes string = '1073741824'

@description('Maximo de pixeles por imagen (anti decompression bomb).')
param maxImagePixels string = '100000000'

@description('Dominios de descarga permitidos (exactos o *.sufijo), separados por coma. Lista inicial a confirmar con la ejecucion de planificacion.')
param allowedDownloadDomains string = 'huggingface.co,*.huggingface.co,*.hf.co,api.roboflow.com,app.roboflow.com,storage.googleapis.com'

// ---------------------------------------------------------------------------
// Variables derivadas
// ---------------------------------------------------------------------------

var containerNames = [
  'raw'
  'curated'
  'annotations'
  'benchmark'
  'artifacts'
]

// Retencion por tiempo (desbloqueada) solo en las fuentes de verdad.
var immutableContainerNames = [
  'raw'
  'benchmark'
]

// La identidad de ingestion NO escribe en benchmark.
var ingestionWritableContainers = [
  'raw'
  'curated'
  'annotations'
  'artifacts'
]

var subnetId = resourceId(subscription().subscriptionId, resourceGroupName, 'Microsoft.Network/virtualNetworks/subnets', vnetName, acaSubnetName)
var logAnalyticsWorkspaceId = resourceId(subscription().subscriptionId, resourceGroupName, 'Microsoft.OperationalInsights/workspaces', logAnalyticsName)

// ---------------------------------------------------------------------------
// Etapa 1: fundacion
// ---------------------------------------------------------------------------

resource rg 'Microsoft.Resources/resourceGroups@2025-03-01' = {
  name: resourceGroupName
  location: location
  tags: tags
}

module network 'modules/network.bicep' = {
  name: 'deploy-network'
  scope: rg
  params: {
    vnetName: vnetName
    location: location
    tags: tags
    vnetAddressPrefix: vnetAddressPrefix
    acaSubnetName: acaSubnetName
    acaSubnetPrefix: acaSubnetPrefix
  }
}

module monitoring 'modules/monitoring.bicep' = {
  name: 'deploy-monitoring'
  scope: rg
  params: {
    workspaceName: logAnalyticsName
    location: location
    tags: tags
    retentionInDays: logRetentionDays
    dailyQuotaGb: logDailyQuotaGb
  }
}

module identity 'modules/identity.bicep' = {
  name: 'deploy-identity'
  scope: rg
  params: {
    identityName: ingestionIdentityName
    location: location
    tags: tags
  }
}

module registry 'modules/registry.bicep' = {
  name: 'deploy-registry'
  scope: rg
  params: {
    registryName: registryName
    location: location
    tags: tags
  }
}

module keyVault 'modules/keyvault.bicep' = {
  name: 'deploy-keyvault'
  scope: rg
  params: {
    keyVaultName: keyVaultName
    location: location
    tags: tags
    softDeleteRetentionInDays: keyVaultSoftDeleteDays
    enablePurgeProtection: keyVaultPurgeProtection
  }
}

module storage 'modules/storage.bicep' = {
  name: 'deploy-storage'
  scope: rg
  dependsOn: [
    network
    monitoring
  ]
  params: {
    storageAccountName: storageAccountName
    location: location
    tags: tags
    containerNames: containerNames
    immutableContainerNames: immutableContainerNames
    enableContainerImmutability: enableContainerImmutability
    immutabilityRetentionDays: immutabilityRetentionDays
    blobSoftDeleteDays: blobSoftDeleteDays
    containerSoftDeleteDays: containerSoftDeleteDays
    subnetId: subnetId
    allowedAdminIps: allowedAdminIps
    logAnalyticsWorkspaceId: logAnalyticsWorkspaceId
  }
}

module budget 'modules/budget.bicep' = if (deployBudget) {
  name: 'deploy-budget'
  scope: subscription()
  params: {
    budgetName: budgetName
    amount: budgetAmount
    startDate: budgetStartDate
    contactEmails: budgetContactEmails
  }
}

// ---------------------------------------------------------------------------
// Etapa 2: acceso (RBAC)
// ---------------------------------------------------------------------------

module rbacData 'modules/rbac-data.bicep' = if (deploymentStage >= 2) {
  name: 'deploy-rbac-data'
  scope: rg
  dependsOn: [
    storage
    identity
  ]
  params: {
    storageAccountName: storageAccountName
    ingestionIdentityName: ingestionIdentityName
    containerNames: containerNames
    ingestionWritableContainers: ingestionWritableContainers
    dataRoleAssignments: dataRoleAssignments
  }
}

module rbacRuntime 'modules/rbac-runtime.bicep' = if (deploymentStage >= 2) {
  name: 'deploy-rbac-runtime'
  scope: rg
  dependsOn: [
    registry
    keyVault
    identity
  ]
  params: {
    registryName: registryName
    keyVaultName: keyVaultName
    ingestionIdentityName: ingestionIdentityName
    secretNames: map(secretEnvMappings, mapping => mapping.secretName)
    assignSecretRoles: assignSecretRoles
  }
}

// ---------------------------------------------------------------------------
// Etapa 3: runtime
// ---------------------------------------------------------------------------

module containerApps 'modules/container-apps.bicep' = if (deploymentStage >= 3) {
  name: 'deploy-container-apps'
  scope: rg
  dependsOn: [
    network
    monitoring
    storage
    rbacData
    rbacRuntime
  ]
  params: {
    location: location
    tags: tags
    containerAppsEnvironmentName: containerAppsEnvironmentName
    jobName: ingestionJobName
    subnetId: subnetId
    logAnalyticsWorkspaceId: logAnalyticsWorkspaceId
    ingestionIdentityName: ingestionIdentityName
    registryName: registryName
    imageName: ingestionImageName
    imageTag: ingestionImageTag
    imageDigest: ingestionImageDigest
    storageAccountName: storageAccountName
    keyVaultName: keyVaultName
    secretEnvMappings: secretEnvMappings
    ingestionContainers: {
      raw: 'raw'
      curated: 'curated'
      annotations: 'annotations'
      artifacts: 'artifacts'
    }
    jobCpu: jobCpu
    jobMemory: jobMemory
    jobTimeoutSeconds: jobTimeoutSeconds
    maxBytesPerDataset: maxBytesPerDataset
    maxFileBytes: maxFileBytes
    maxImagePixels: maxImagePixels
    allowedDownloadDomains: allowedDownloadDomains
  }
}

// ---------------------------------------------------------------------------
// Salidas (solo nombres; sin secretos)
// ---------------------------------------------------------------------------

output resourceGroupName string = rg.name
output storageAccountName string = storageAccountName
output registryLoginServer string = '${registryName}${environment().suffixes.acrLoginServer}'
output ingestionJobName string = ingestionJobName
output deployedStage int = deploymentStage
