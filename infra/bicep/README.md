# infra/bicep

Plantillas [Bicep](https://learn.microsoft.com/azure/azure-resource-manager/bicep/)
para Azure. **Estado: planificado; sin plantillas ni despliegues todavía.**

| Carpeta             | Propósito                                                       |
| ------------------- | --------------------------------------------------------------- |
| `modules/`          | Módulos reutilizables (uno por recurso o grupo de recursos)     |
| `environments/dev/` | Parámetros y composición del entorno de desarrollo              |

## Recursos candidatos (por decidir)

Aún no se han seleccionado los servicios definitivos. Se contemplan, por
ejemplo, almacenamiento para datos y artefactos, acceso a modelos en
Microsoft Foundry, cómputo para inferencia y entrenamiento remoto, gestión de
secretos y monitoreo. Cada decisión se documentará en
[docs/architecture/README.md](../../docs/architecture/README.md) antes de
escribir su módulo.

## Reglas

- Sin secretos en plantillas ni parámetros; preferir identidades
  administradas y Microsoft Entra ID.
- Parámetros específicos de una máquina: usar `*.local.bicepparam` (ignorado).
- No desplegar sin revisión previa en Pull Request.
