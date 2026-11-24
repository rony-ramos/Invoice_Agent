// RBAC de datos a nivel de CONTENEDOR (nunca de cuenta, RG ni suscripcion).
//
// - La Managed Identity de ingestion recibe `Storage Blob Data Contributor` solo
//   en los contenedores de `ingestionWritableContainers` (raw, curated,
//   annotations y artifacts; sin escritura en benchmark).
// - `dataRoleAssignments` (opcional) permite conceder `reader`/`contributor` a
//   personas o grupos por contenedor segun la matriz de permisos. Los
//   principalId son identificadores de tu tenant: NO se guardan en Git, se
//   pasan en un archivo `*.local.bicepparam` (ignorado por Git).
//
// Los nombres de las asignaciones son deterministicos con guid(), por lo que
// reejecutar el despliegue no crea duplicados.

@description('Nombre de la cuenta de almacenamiento (ya desplegada).')
param storageAccountName string

@description('Nombre de la identidad administrada de ingestion (ya desplegada).')
param ingestionIdentityName string

@description('Todos los contenedores de la cuenta.')
param containerNames array

@description('Contenedores donde la identidad de ingestion puede escribir.')
param ingestionWritableContainers array

@description('Asignaciones adicionales: [{ principalId, principalType (User|Group|ServicePrincipal), role (reader|contributor), containers: [..] }].')
param dataRoleAssignments array = []

var roleDefinitionIds = {
  // Roles integrados de Azure (identificadores publicos).
  reader: '2a2b9908-6ea1-4ae2-8e65-a410df84e7d1' // Storage Blob Data Reader
  contributor: 'ba92f5b4-2d11-453d-a403-e96b0029c9fe' // Storage Blob Data Contributor
}

resource storage 'Microsoft.Storage/storageAccounts@2025-01-01' existing = {
  name: storageAccountName
}

resource blobService 'Microsoft.Storage/storageAccounts/blobServices@2025-01-01' existing = {
  parent: storage
  name: 'default'
}

resource containers 'Microsoft.Storage/storageAccounts/blobServices/containers@2025-01-01' existing = [for name in containerNames: {
  parent: blobService
  name: name
}]

resource ingestionIdentity 'Microsoft.ManagedIdentity/userAssignedIdentities@2024-11-30' existing = {
  name: ingestionIdentityName
}

resource ingestionAssignments 'Microsoft.Authorization/roleAssignments@2022-04-01' = [for name in ingestionWritableContainers: {
  name: guid(containers[indexOf(containerNames, name)].id, ingestionIdentity.id, roleDefinitionIds.contributor)
  scope: containers[indexOf(containerNames, name)]
  properties: {
    roleDefinitionId: subscriptionResourceId('Microsoft.Authorization/roleDefinitions', roleDefinitionIds.contributor)
    principalId: ingestionIdentity.properties.principalId
    principalType: 'ServicePrincipal'
  }
}]

var peopleAssignments = flatten(map(dataRoleAssignments, assignment => map(assignment.containers, containerName => {
  principalId: assignment.principalId
  principalType: assignment.principalType
  role: assignment.role
  container: containerName
})))

resource peopleRoleAssignments 'Microsoft.Authorization/roleAssignments@2022-04-01' = [for assignment in peopleAssignments: {
  name: guid(containers[indexOf(containerNames, assignment.container)].id, assignment.principalId, roleDefinitionIds[assignment.role])
  scope: containers[indexOf(containerNames, assignment.container)]
  properties: {
    roleDefinitionId: subscriptionResourceId('Microsoft.Authorization/roleDefinitions', roleDefinitionIds[assignment.role])
    principalId: assignment.principalId
    principalType: assignment.principalType
  }
}]
