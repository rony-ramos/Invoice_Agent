// Runtime de ingestion: Azure Container Apps Job (unico runtime de esta fase).
//
// - Entorno de perfiles de carga de trabajo (solo perfil Consumption: sin costo
//   fijo de perfiles dedicados) integrado en la subnet de la VNet aprobada.
// - Job manual (bajo demanda), 1 replica, sin reintentos, timeout estricto y
//   CPU/RAM fijos. Termina al completar.
// - Imagen privada desde ACR Basic, descargada con la Managed Identity (AcrPull).
// - Secretos externos como referencias a Key Vault (Key Vault Secrets User) y
//   expuestos SOLO como variables de entorno; nunca en argumentos ni en URL.
// - Sin claves, SAS ni cadenas de conexion de Storage: el codigo usa unicamente
//   la Managed Identity (fail-closed).
// - No incluye Foundry ni Azure ML (fuera del alcance de esta fase).
//
// Requisitos previos (etapa 3): imagen ya publicada en el ACR, secretos creados
// en Key Vault y roles asignados (etapa 2). Ver infra/bicep/README.md.

@description('Region de Azure.')
param location string

@description('Etiquetas comunes.')
param tags object

@description('Nombre del entorno de Container Apps.')
param containerAppsEnvironmentName string

@description('Nombre del Container Apps Job.')
param jobName string

@description('Id de la subnet delegada a Microsoft.App/environments.')
param subnetId string

@description('Id del Log Analytics Workspace (vacio = sin logs).')
param logAnalyticsWorkspaceId string

@description('Nombre de la identidad administrada de ingestion.')
param ingestionIdentityName string

@description('Nombre del Azure Container Registry.')
param registryName string

@description('Nombre de la imagen en el registro (sin tag ni digest).')
param imageName string

@description('Tag de la imagen (se ignora si se indica digest).')
param imageTag string

@description('Digest de la imagen (sha256:...). Recomendado: fija la imagen inmutable.')
param imageDigest string

@description('Nombre de la cuenta de almacenamiento.')
param storageAccountName string

@description('Nombre del Key Vault.')
param keyVaultName string

@description('Mapeo de secretos: [{ envName, secretName }]. El valor llega por referencia a Key Vault.')
param secretEnvMappings array

@description('Nombres de contenedores que el job puede usar: { raw, curated, annotations, artifacts }.')
param ingestionContainers object

@description('CPU del contenedor como cadena decimal (p. ej. "1.0").')
param jobCpu string

@description('Memoria del contenedor (p. ej. "2Gi").')
param jobMemory string

@description('Timeout de la replica en segundos.')
@minValue(60)
@maxValue(86400)
param jobTimeoutSeconds int

@description('Maximo de bytes a descargar por dataset (cadena numerica).')
param maxBytesPerDataset string

@description('Maximo de bytes por archivo (cadena numerica).')
param maxFileBytes string

@description('Maximo de pixeles por imagen (proteccion contra decompression bombs).')
param maxImagePixels string

@description('Dominios permitidos para descargas, separados por coma (exactos o *.sufijo).')
param allowedDownloadDomains string

var registryServer = '${registryName}${environment().suffixes.acrLoginServer}'
var imageReference = empty(imageDigest) ? '${registryServer}/${imageName}:${imageTag}' : '${registryServer}/${imageName}@${imageDigest}'

resource ingestionIdentity 'Microsoft.ManagedIdentity/userAssignedIdentities@2024-11-30' existing = {
  name: ingestionIdentityName
}

resource containerAppsEnvironment 'Microsoft.App/managedEnvironments@2025-01-01' = {
  name: containerAppsEnvironmentName
  location: location
  tags: tags
  properties: {
    vnetConfiguration: {
      infrastructureSubnetId: subnetId
      internal: false
    }
    workloadProfiles: [
      {
        name: 'Consumption'
        workloadProfileType: 'Consumption'
      }
    ]
    zoneRedundant: false
    appLogsConfiguration: {
      // 'azure-monitor' enruta los logs por Diagnostic Settings (sin claves del
      // workspace en la configuracion del entorno).
      destination: empty(logAnalyticsWorkspaceId) ? 'none' : 'azure-monitor'
    }
  }
}

// Ver nota en storage.bicep sobre la version de Diagnostic Settings.
#disable-next-line use-recent-api-versions
resource environmentDiagnostics 'Microsoft.Insights/diagnosticSettings@2021-05-01-preview' = if (!empty(logAnalyticsWorkspaceId)) {
  name: 'diag-container-apps-env'
  scope: containerAppsEnvironment
  properties: {
    workspaceId: logAnalyticsWorkspaceId
    logs: [
      {
        category: 'ContainerAppConsoleLogs'
        enabled: true
      }
      {
        category: 'ContainerAppSystemLogs'
        enabled: true
      }
    ]
  }
}

var secretReferences = [for mapping in secretEnvMappings: {
  name: mapping.secretName
  keyVaultUrl: 'https://${keyVaultName}${environment().suffixes.keyvaultDns}/secrets/${mapping.secretName}'
  identity: ingestionIdentity.id
}]

var secretEnvironment = [for mapping in secretEnvMappings: {
  name: mapping.envName
  secretRef: mapping.secretName
}]

var plainEnvironment = [
  {
    name: 'AZURE_CLIENT_ID'
    value: ingestionIdentity.properties.clientId
  }
  {
    name: 'AZURE_STORAGE_ACCOUNT_NAME'
    value: storageAccountName
  }
  {
    name: 'AZURE_STORAGE_CONTAINER_RAW'
    value: ingestionContainers.raw
  }
  {
    name: 'AZURE_STORAGE_CONTAINER_CURATED'
    value: ingestionContainers.curated
  }
  {
    name: 'AZURE_STORAGE_CONTAINER_ANNOTATIONS'
    value: ingestionContainers.annotations
  }
  {
    name: 'AZURE_STORAGE_CONTAINER_ARTIFACTS'
    value: ingestionContainers.artifacts
  }
  // Sin INGEST_MODE a proposito: la imagen declara `CMD ["selfcheck"]`, asi que una ejecucion sin
  // argumentos solo valida la configuracion (sin red ni escrituras). `plan` e `ingest` se piden
  // de forma explicita al iniciar la ejecucion (`--args plan` / `--args ingest`) y el dataset
  // llega por INGEST_DATASET_ID (ver infra/bicep/README.md, "Operar el job").
  {
    name: 'INGEST_CATALOG_PATH'
    value: '/app/data/catalog/datasets.yaml'
  }
  {
    name: 'INGEST_MAX_BYTES_PER_DATASET'
    value: maxBytesPerDataset
  }
  {
    name: 'INGEST_MAX_FILE_BYTES'
    value: maxFileBytes
  }
  {
    name: 'INGEST_MAX_IMAGE_PIXELS'
    value: maxImagePixels
  }
  {
    name: 'INGEST_ALLOWED_DOMAINS'
    value: allowedDownloadDomains
  }
]

resource ingestionJob 'Microsoft.App/jobs@2025-01-01' = {
  name: jobName
  location: location
  tags: tags
  identity: {
    type: 'UserAssigned'
    userAssignedIdentities: {
      '${ingestionIdentity.id}': {}
    }
  }
  properties: {
    environmentId: containerAppsEnvironment.id
    workloadProfileName: 'Consumption'
    configuration: {
      triggerType: 'Manual'
      replicaTimeout: jobTimeoutSeconds
      replicaRetryLimit: 0
      manualTriggerConfig: {
        parallelism: 1
        replicaCompletionCount: 1
      }
      registries: [
        {
          server: registryServer
          identity: ingestionIdentity.id
        }
      ]
      secrets: secretReferences
    }
    template: {
      containers: [
        {
          name: 'ingest'
          image: imageReference
          resources: {
            cpu: json(jobCpu)
            memory: jobMemory
          }
          env: concat(plainEnvironment, secretEnvironment)
        }
      ]
    }
  }
}
