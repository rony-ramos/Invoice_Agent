// Log Analytics Workspace con tope diario de ingesta.
//
// Destino de: Diagnostic Settings de Blob (StorageWrite/StorageDelete) y logs
// del entorno de Container Apps. El tope diario evita sobrecostos accidentales.

@description('Nombre del workspace.')
param workspaceName string

@description('Region de Azure.')
param location string

@description('Etiquetas comunes.')
param tags object

@description('Retencion de datos en dias.')
@minValue(30)
@maxValue(730)
param retentionInDays int

@description('Tope diario de ingesta en GB, como cadena decimal (p. ej. "0.1"). Bicep no tiene tipo decimal.')
param dailyQuotaGb string

resource workspace 'Microsoft.OperationalInsights/workspaces@2025-02-01' = {
  name: workspaceName
  location: location
  tags: tags
  properties: {
    sku: {
      name: 'PerGB2018'
    }
    retentionInDays: retentionInDays
    workspaceCapping: {
      dailyQuotaGb: json(dailyQuotaGb)
    }
    features: {
      // Solo Entra ID: sin claves compartidas del workspace.
      disableLocalAuth: true
    }
    publicNetworkAccessForIngestion: 'Enabled'
    publicNetworkAccessForQuery: 'Enabled'
  }
}

output workspaceId string = workspace.id
