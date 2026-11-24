// Storage Account de datos (StorageV2, Standard_LRS, Hot) con 5 contenedores.
//
// Seguridad (aprobada en Fase 1):
//  - Solo HTTPS y TLS 1.2+, sin acceso anonimo, sin Shared Key (solo Entra ID),
//    OAuth por defecto, sin replicacion entre tenants.
//  - Firewall: defaultAction Deny + bypass de servicios de confianza + regla de
//    VNet para la subnet de Container Apps (Service Endpoint Microsoft.Storage).
//    PROHIBIDO depender de ipRules con la IP publica de salida de Container Apps.
//    `allowedAdminIps` es solo para IPs administrativas temporales.
//  - Soft delete de blobs y contenedores; sin versionado indiscriminado.
//  - Retencion por tiempo a nivel de contenedor (desbloqueada) opcional para
//    `raw` y `benchmark`; NUNCA se bloquea desde este template.

@description('Nombre de la cuenta (3-24 caracteres, minusculas y numeros, unico global).')
@minLength(3)
@maxLength(24)
param storageAccountName string

@description('Region de Azure.')
param location string

@description('Etiquetas comunes.')
param tags object

@description('Contenedores a crear (todos con publicAccess None).')
param containerNames array

@description('Contenedores con retencion por tiempo (subconjunto de containerNames).')
param immutableContainerNames array

@description('Crear las politicas de retencion (desbloqueadas). Activar tras validar la primera ingesta.')
param enableContainerImmutability bool

@description('Dias de retencion de las politicas desbloqueadas.')
@minValue(1)
@maxValue(146000)
param immutabilityRetentionDays int

@description('Dias de soft delete de blobs.')
@minValue(1)
@maxValue(365)
param blobSoftDeleteDays int

@description('Dias de soft delete de contenedores.')
@minValue(1)
@maxValue(365)
param containerSoftDeleteDays int

@description('Id de la subnet de Container Apps (vacio = sin regla de VNet).')
param subnetId string

@description('IPs administrativas temporales permitidas (formato IPv4 o CIDR). Vacio por defecto; la IP local es dinamica, anadirla solo mientras se necesite.')
param allowedAdminIps array

@description('Id del Log Analytics Workspace para Diagnostic Settings (vacio = sin diagnosticos).')
param logAnalyticsWorkspaceId string

resource storage 'Microsoft.Storage/storageAccounts@2025-01-01' = {
  name: storageAccountName
  location: location
  tags: tags
  kind: 'StorageV2'
  sku: {
    name: 'Standard_LRS'
  }
  properties: {
    accessTier: 'Hot'
    supportsHttpsTrafficOnly: true
    minimumTlsVersion: 'TLS1_2'
    allowBlobPublicAccess: false
    allowSharedKeyAccess: false
    defaultToOAuthAuthentication: true
    allowCrossTenantReplication: false
    isHnsEnabled: false
    isSftpEnabled: false
    publicNetworkAccess: 'Enabled'
    networkAcls: {
      defaultAction: 'Deny'
      bypass: 'AzureServices'
      virtualNetworkRules: empty(subnetId) ? [] : [
        {
          id: subnetId
          action: 'Allow'
        }
      ]
      ipRules: [for ip in allowedAdminIps: {
        value: ip
        action: 'Allow'
      }]
    }
  }
}

resource blobService 'Microsoft.Storage/storageAccounts/blobServices@2025-01-01' = {
  parent: storage
  name: 'default'
  properties: {
    deleteRetentionPolicy: {
      enabled: true
      days: blobSoftDeleteDays
    }
    containerDeleteRetentionPolicy: {
      enabled: true
      days: containerSoftDeleteDays
    }
    isVersioningEnabled: false
    changeFeed: {
      enabled: false
    }
  }
}

resource containers 'Microsoft.Storage/storageAccounts/blobServices/containers@2025-01-01' = [for name in containerNames: {
  parent: blobService
  name: name
  properties: {
    publicAccess: 'None'
  }
}]

resource immutabilityPolicies 'Microsoft.Storage/storageAccounts/blobServices/containers/immutabilityPolicies@2025-01-01' = [for name in immutableContainerNames: if (enableContainerImmutability) {
  parent: containers[indexOf(containerNames, name)]
  name: 'default'
  properties: {
    immutabilityPeriodSinceCreationInDays: immutabilityRetentionDays
    allowProtectedAppendWrites: false
  }
}]

// 2021-05-01-preview es la version vigente de Diagnostic Settings (la unica
// estable, 2016-09-01, es anterior y no es la recomendada para logs de recursos).
#disable-next-line use-recent-api-versions
resource blobDiagnostics 'Microsoft.Insights/diagnosticSettings@2021-05-01-preview' = if (!empty(logAnalyticsWorkspaceId)) {
  name: 'diag-blob-write-delete'
  scope: blobService
  properties: {
    workspaceId: logAnalyticsWorkspaceId
    logs: [
      {
        category: 'StorageWrite'
        enabled: true
      }
      {
        category: 'StorageDelete'
        enabled: true
      }
    ]
  }
}

output storageAccountId string = storage.id
