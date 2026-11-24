# infra

Infraestructura como código para la plataforma Azure de Invoice Agent.

**Estado: planificado. No hay recursos de Azure creados ni plantillas
desplegadas.** Este repositorio solo contiene la estructura de carpetas.

- [`bicep/`](bicep/README.md): plantillas Bicep (módulos y entornos).

## Reglas

- Ninguna plantilla debe contener secretos, claves ni cadenas de conexión.
- Los archivos de parámetros locales (`*.local.json`, `*.local.bicepparam`) y
  el estado de herramientas (`*.tfstate`) están excluidos de Git.
- Los despliegues se hacen solo tras revisión en Pull Request y no forman
  parte de la etapa de inicialización del repositorio.
