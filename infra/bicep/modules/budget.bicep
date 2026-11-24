// Presupuesto mensual de la suscripcion (OPCIONAL; solo si fue aprobado).
//
// Es una alerta temprana, no un freno: el limite real del FreeTrial es el
// spending limit de la suscripcion. Los correos de contacto son datos
// personales: se pasan en un archivo *.local.bicepparam (ignorado por Git),
// nunca en el repositorio.

targetScope = 'subscription'

@description('Nombre del presupuesto.')
param budgetName string

@description('Monto mensual en la moneda de facturacion de la cuenta.')
@minValue(1)
param amount int

@description('Primer dia de un mes (YYYY-MM-01), actual o futuro.')
param startDate string

@description('Correos que reciben las alertas.')
@minLength(1)
param contactEmails array

resource budget 'Microsoft.Consumption/budgets@2026-06-01' = {
  name: budgetName
  properties: {
    category: 'Cost'
    amount: amount
    timeGrain: 'Monthly'
    timePeriod: {
      startDate: startDate
    }
    notifications: {
      actual50: {
        enabled: true
        operator: 'GreaterThan'
        threshold: 50
        thresholdType: 'Actual'
        contactEmails: contactEmails
      }
      actual80: {
        enabled: true
        operator: 'GreaterThan'
        threshold: 80
        thresholdType: 'Actual'
        contactEmails: contactEmails
      }
      forecast100: {
        enabled: true
        operator: 'GreaterThan'
        threshold: 100
        thresholdType: 'Forecasted'
        contactEmails: contactEmails
      }
    }
  }
}
