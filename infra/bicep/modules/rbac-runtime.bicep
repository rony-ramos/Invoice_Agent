// RBAC del runtime de ingestion.
//
// - AcrPull sobre el registro (para que el job descargue su imagen privada).
// - Key Vault Secrets User acotado a CADA SECRETO requerido (no al vault).
//   Los secretos deben existir antes (este template no los crea): por eso la
//   asignacion por secreto se activa con `assignSecretRoles`.

@description('Nombre del registro (ya desplegado).')
param registryName string

@description('Nombre del Key Vault (ya desplegado).')
param keyVaultName string

@description('Nombre de la identidad administrada de ingestion (ya desplegada).')
param ingestionIdentityName string

@description('Nombres de los secretos que el job puede leer (deben existir en el vault).')
param secretNames array

@description('Crear las asignaciones por secreto. Activar solo cuando los secretos ya existen.')
param assignSecretRoles bool

var acrPullRoleId = '7f951dda-4ed3-4680-a7ca-43fe172d538d' // AcrPull
var keyVaultSecretsUserRoleId = '4633458b-17de-408a-b874-0521c86d9bf5' // Key Vault Secrets User

resource ingestionIdentity 'Microsoft.ManagedIdentity/userAssignedIdentities@2024-11-30' existing = {
  name: ingestionIdentityName
}

resource registry 'Microsoft.ContainerRegistry/registries@2025-04-01' existing = {
  name: registryName
}

resource acrPullAssignment 'Microsoft.Authorization/roleAssignments@2022-04-01' = {
  name: guid(registry.id, ingestionIdentity.id, acrPullRoleId)
  scope: registry
  properties: {
    roleDefinitionId: subscriptionResourceId('Microsoft.Authorization/roleDefinitions', acrPullRoleId)
    principalId: ingestionIdentity.properties.principalId
    principalType: 'ServicePrincipal'
  }
}

resource keyVault 'Microsoft.KeyVault/vaults@2025-05-01' existing = {
  name: keyVaultName
}

resource secrets 'Microsoft.KeyVault/vaults/secrets@2025-05-01' existing = [for name in secretNames: if (assignSecretRoles) {
  parent: keyVault
  name: name
}]

resource secretUserAssignments 'Microsoft.Authorization/roleAssignments@2022-04-01' = [for (name, index) in secretNames: if (assignSecretRoles) {
  name: guid(secrets[index].id, ingestionIdentity.id, keyVaultSecretsUserRoleId)
  scope: secrets[index]
  properties: {
    roleDefinitionId: subscriptionResourceId('Microsoft.Authorization/roleDefinitions', keyVaultSecretsUserRoleId)
    principalId: ingestionIdentity.properties.principalId
    principalType: 'ServicePrincipal'
  }
}]
