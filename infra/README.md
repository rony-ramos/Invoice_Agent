# infra

Infraestructura como código para la plataforma Azure de Invoice Agent.

**Estado: desplegada en `dev` (etapas 1 a 3 en `rg-invoice-agent-dev`).** Las
plantillas Bicep compilan, pasan el linter y su *what-if* (solo lectura) es
correcto. Quedan pendientes, y requieren aprobación explícita, el candado
`CanNotDelete`, el presupuesto y los secretos con sus roles. Cualquier cambio
en Azure se aplica por etapas y nunca sobre `rg-ronyramos2026-1438`.

- [`bicep/`](bicep/README.md): plantillas, parámetros, etapas, comandos de
  despliegue propuestos, reversión y costos.
- Diseño y decisiones: [docs/architecture/azure-data-platform.md](../docs/architecture/azure-data-platform.md).

## Reglas

- Ninguna plantilla debe contener secretos, claves ni cadenas de conexión.
- Los valores personales o sensibles (correos del presupuesto, identificadores
  de personas, IPs administrativas) van en archivos locales
  (`*.local.json`, `*.local.bicepparam`), excluidos de Git junto con el estado
  de herramientas (`*.tfstate`).
- Los despliegues se hacen solo tras revisión en Pull Request y aprobación
  explícita.
