// Red de la plataforma (Opcion A, costo fijo USD 0).
//
// VNet + una subnet delegada a Microsoft.App/environments con Service Endpoint
// Microsoft.Storage. El Storage Account permite esa subnet en sus reglas de red
// (ver storage.bicep); no se usan IP de salida de Container Apps ni Private
// Endpoints (que tienen costo fijo mensual).

@description('Nombre de la VNet.')
param vnetName string

@description('Region de Azure.')
param location string

@description('Etiquetas comunes.')
param tags object

@description('Espacio de direcciones de la VNet (CIDR).')
param vnetAddressPrefix string

@description('Nombre de la subnet de Container Apps.')
param acaSubnetName string

@description('CIDR de la subnet de Container Apps. /27 es el minimo para un entorno de perfiles de carga de trabajo, pero la subnet de un entorno existente no se puede redimensionar: se usa /24 (sin costo) para no quedar bloqueado si se anaden perfiles dedicados.')
param acaSubnetPrefix string

resource vnet 'Microsoft.Network/virtualNetworks@2025-01-01' = {
  name: vnetName
  location: location
  tags: tags
  properties: {
    addressSpace: {
      addressPrefixes: [
        vnetAddressPrefix
      ]
    }
  }
}

resource acaSubnet 'Microsoft.Network/virtualNetworks/subnets@2025-01-01' = {
  parent: vnet
  name: acaSubnetName
  properties: {
    addressPrefix: acaSubnetPrefix
    delegations: [
      {
        name: 'Microsoft.App.environments'
        properties: {
          serviceName: 'Microsoft.App/environments'
        }
      }
    ]
    serviceEndpoints: [
      {
        service: 'Microsoft.Storage'
        locations: [
          location
        ]
      }
    ]
  }
}

output acaSubnetId string = acaSubnet.id
