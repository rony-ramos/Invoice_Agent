// Azure Container Registry Basic (privado).
//
// - Sin usuario administrador (solo Entra ID / Managed Identity con AcrPull).
// - Sin pull anonimo: en SKU Basic esta deshabilitado por diseno y no es configurable
//   (la propiedad `anonymousPullEnabled` solo existe en Standard y Premium), por eso
//   NO se declara aqui. Una prueba estatica exige que siga sin declararse.
// - SKU Basic: no admite reglas de red ni Private Link (son de Premium); el
//   control de acceso es RBAC. Costo de lista aproximado: ~USD 5/mes.

@description('Nombre del registro (5-50 caracteres alfanumericos, unico global).')
@minLength(5)
@maxLength(50)
param registryName string

@description('Region de Azure.')
param location string

@description('Etiquetas comunes.')
param tags object

resource registry 'Microsoft.ContainerRegistry/registries@2025-04-01' = {
  name: registryName
  location: location
  tags: tags
  sku: {
    name: 'Basic'
  }
  properties: {
    adminUserEnabled: false
    publicNetworkAccess: 'Enabled'
  }
}

output registryId string = registry.id
output registryLoginServer string = registry.properties.loginServer
