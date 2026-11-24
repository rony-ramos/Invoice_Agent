// Key Vault Standard con autorizacion RBAC (sin access policies).
//
// Guarda los secretos externos de la ingestion (token de Roboflow y, si hace
// falta, de Hugging Face). Este template NO crea secretos: los valores se
// cargan manualmente tras el despliegue (ver README de infra/bicep).

@description('Nombre del Key Vault (3-24 caracteres, unico global).')
@minLength(3)
@maxLength(24)
param keyVaultName string

@description('Region de Azure.')
param location string

@description('Etiquetas comunes.')
param tags object

@description('Dias de retencion tras borrado logico (7-90).')
@minValue(7)
@maxValue(90)
param softDeleteRetentionInDays int

@description('Proteccion contra purga. En dev se deja desactivada para poder recrear el vault durante el FreeTrial; usar true en produccion.')
param enablePurgeProtection bool

resource keyVault 'Microsoft.KeyVault/vaults@2025-05-01' = {
  name: keyVaultName
  location: location
  tags: tags
  properties: {
    tenantId: tenant().tenantId
    sku: {
      family: 'A'
      name: 'standard'
    }
    enableRbacAuthorization: true
    enableSoftDelete: true
    softDeleteRetentionInDays: softDeleteRetentionInDays
    // Importante: ARM rechaza `enablePurgeProtection: false` (la proteccion es
    // irreversible una vez activada). Cuando no se pide, se OMITE la propiedad.
    enablePurgeProtection: enablePurgeProtection ? true : null
    enabledForDeployment: false
    enabledForDiskEncryption: false
    enabledForTemplateDeployment: false
    publicNetworkAccess: 'Enabled'
    networkAcls: {
      defaultAction: 'Allow'
      bypass: 'AzureServices'
    }
  }
}

output keyVaultId string = keyVault.id
