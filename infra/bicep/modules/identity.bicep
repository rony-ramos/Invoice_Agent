// Managed Identity (asignada por el usuario) de la ingestion.
//
// Es una identidad separada del Container Apps Job para poder concederle roles
// ANTES de crear el job (AcrPull para descargar la imagen y Key Vault Secrets
// User para resolver secretos al iniciar). No requiere secretos.

@description('Nombre de la identidad administrada.')
param identityName string

@description('Region de Azure.')
param location string

@description('Etiquetas comunes.')
param tags object

resource identity 'Microsoft.ManagedIdentity/userAssignedIdentities@2024-11-30' = {
  name: identityName
  location: location
  tags: tags
}

output identityId string = identity.id
output identityPrincipalId string = identity.properties.principalId
output identityClientId string = identity.properties.clientId
